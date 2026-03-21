package org.thoughtcrime.securesms.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import org.thoughtcrime.securesms.BuildConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.getFeatureConfig
import io.reactivex.rxjava3.core.Single
import io.reactivex.rxjava3.schedulers.Schedulers
import org.signal.core.util.logging.Log
import org.thoughtcrime.securesms.database.SignalDatabase
import org.thoughtcrime.securesms.media.DecryptableUriMediaInput
import org.thoughtcrime.securesms.mms.PartAuthority
import java.io.File
import java.net.URL
import java.nio.ByteBuffer

/**
 * Manages on-device speech-to-text transcription for voice notes using Whisper tiny
 * via the sherpa-onnx library. All processing is local; no audio ever leaves the device.
 *
 * The Whisper model files (~97 MB total) are downloaded once from HuggingFace into the
 * app's private files directory on first use. Transcription results are persisted in the
 * attachment database and survive app restarts.
 */
object VoiceNoteTranscriptionRepository {

  private val TAG = Log.tag(VoiceNoteTranscriptionRepository::class.java)

  private const val MODEL_BASE_URL =
    "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny.en/resolve/main/"
  private const val MODEL_DIR_NAME = "sherpa-whisper-tiny"
  private const val ENCODER_FILE  = "tiny.en-encoder.int8.onnx"
  private const val DECODER_FILE  = "tiny.en-decoder.int8.onnx"
  private const val TOKENS_FILE   = "tiny.en-tokens.txt"
  private const val SAMPLE_RATE   = 16000

  @Volatile private var recognizer: OfflineRecognizer? = null

  /**
   * Returns a persisted transcription if available, otherwise decodes the audio,
   * runs Whisper inference, and saves the result. Emits on an IO thread.
   *
   * @param context Application context.
   * @param uri     URI of the voice note attachment.
   * @param onModelDownloadProgress Callback invoked with 0..100 during model download.
   */
  fun transcribe(
    context: Context,
    uri: Uri,
    onModelDownloadProgress: (Int) -> Unit = {}
  ): Single<String> {
    return Single.fromCallable {
      val attachmentId = PartAuthority.requireAttachmentId(uri)
      val cached = SignalDatabase.attachments.getTranscription(attachmentId)
      if (cached != null) {
        cached
      } else {
        val text = doTranscribe(context, uri, onModelDownloadProgress)
        if (text.isNotEmpty()) {
          SignalDatabase.attachments.setTranscription(attachmentId, text)
        }
        text
      }
    }.subscribeOn(Schedulers.io())
  }

  /** Java-friendly overload without a progress callback. */
  @JvmStatic
  fun transcribe(context: Context, uri: Uri): Single<String> = transcribe(context, uri) {}

  /** Java-friendly overload that fires [onDownloadStart] once if a model download is needed. */
  @JvmStatic
  fun transcribe(context: Context, uri: Uri, onDownloadStart: Runnable): Single<String> {
    var notified = false
    return transcribe(context, uri) {
      if (!notified) {
        notified = true
        onDownloadStart.run()
      }
    }
  }

  private fun doTranscribe(
    context: Context,
    uri: Uri,
    onProgress: (Int) -> Unit
  ): String {
    val rec = getOrLoadRecognizer(context.applicationContext, onProgress)
    val pcm = decodeToPcm(context.applicationContext, uri)
    return runInference(rec, pcm)
  }

  @Synchronized
  private fun getOrLoadRecognizer(context: Context, onProgress: (Int) -> Unit): OfflineRecognizer {
    recognizer?.let { return it }

    val modelDir = File(context.filesDir, MODEL_DIR_NAME)
    if (!modelDir.exists()) {
      modelDir.mkdirs()
    }

    val files = listOf(ENCODER_FILE, DECODER_FILE, TOKENS_FILE)
    val totalBytes = files.sumOf { estimatedSize(it) }
    var downloadedBytes = 0L

    for (fileName in files) {
      val dest = File(modelDir, fileName)
      if (!dest.exists()) {
        Log.i(TAG, "Downloading $fileName...")
        downloadFile(URL("$MODEL_BASE_URL$fileName"), dest) { chunk ->
          downloadedBytes += chunk
          if (totalBytes > 0) onProgress((downloadedBytes * 100 / totalBytes).toInt())
        }
      }
    }

    Log.i(TAG, "Loading Whisper recognizer...")
    val config = OfflineRecognizerConfig(
      featConfig = getFeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
      modelConfig = OfflineModelConfig(
        whisper = OfflineWhisperModelConfig(
          encoder = File(modelDir, ENCODER_FILE).absolutePath,
          decoder = File(modelDir, DECODER_FILE).absolutePath,
        ),
        tokens = File(modelDir, TOKENS_FILE).absolutePath,
      ),
    )
    return OfflineRecognizer(assetManager = null, config = config).also { recognizer = it }
  }

  private fun estimatedSize(fileName: String): Long = when (fileName) {
    ENCODER_FILE -> 12_000_000L
    DECODER_FILE -> 85_000_000L
    else         -> 100_000L
  }

  private fun downloadFile(url: URL, dest: File, onBytes: (Long) -> Unit) {
    val tmp = File(dest.parent, "${dest.name}.tmp")
    val connection = url.openConnection()
    connection.setRequestProperty("Authorization", "Bearer ${BuildConfig.HUGGING_FACE_TOKEN}")
    connection.connect()
    tmp.outputStream().use { out ->
      connection.getInputStream().use { input ->
        val buf = ByteArray(8192)
        var n: Int
        while (input.read(buf).also { n = it } != -1) {
          out.write(buf, 0, n)
          onBytes(n.toLong())
        }
      }
    }
    tmp.renameTo(dest)
  }

  private fun runInference(rec: OfflineRecognizer, pcm: ShortArray): String {
    val floatPcm = FloatArray(pcm.size) { pcm[it] / 32768f }
    val stream = rec.createStream()
    stream.acceptWaveform(floatPcm, sampleRate = SAMPLE_RATE)
    rec.decode(stream)
    val text = rec.getResult(stream).text.trim()
    stream.release()
    return text
  }

  /**
   * Decodes the voice note to PCM 16-bit 16kHz mono using [MediaExtractor] + [MediaCodec],
   * resampling to 16 kHz as needed.
   */
  private fun decodeToPcm(context: Context, uri: Uri): ShortArray {
    val mediaInput = DecryptableUriMediaInput.createForUri(context, uri)
    val extractor = mediaInput.createExtractor()
    val format = extractor.getTrackFormat(0)
    val mime = format.getString(MediaFormat.KEY_MIME)
      ?: throw IllegalStateException("No MIME type")

    val sourceRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
      format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
    } else {
      SAMPLE_RATE
    }

    val codec = MediaCodec.createDecoderByType(mime)
    codec.configure(format, null, null, 0)
    codec.start()
    extractor.selectTrack(0)

    val pcmBuffer = mutableListOf<Short>()
    val info = MediaCodec.BufferInfo()
    var inputEOS = false
    var outputEOS = false

    while (!outputEOS) {
      if (!inputEOS) {
        val inIdx = codec.dequeueInputBuffer(5000)
        if (inIdx >= 0) {
          val buf = codec.getInputBuffer(inIdx)!!
          val size = extractor.readSampleData(buf, 0)
          if (size < 0) {
            codec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            inputEOS = true
          } else {
            codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime, 0)
            extractor.advance()
          }
        }
      }

      when (val outIdx = codec.dequeueOutputBuffer(info, 5000)) {
        MediaCodec.INFO_TRY_AGAIN_LATER, MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {}
        else -> if (outIdx >= 0) {
          val outBuf: ByteBuffer = codec.getOutputBuffer(outIdx)!!
          val channels = codec.outputFormat
            .let { if (it.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) it.getInteger(MediaFormat.KEY_CHANNEL_COUNT) else 1 }
          while (outBuf.remaining() >= 2) {
            val sample = outBuf.short
            if (channels > 1) {
              repeat(channels - 1) { outBuf.short }
            }
            pcmBuffer.add(sample)
          }
          codec.releaseOutputBuffer(outIdx, false)
          if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
            outputEOS = true
          }
        }
      }
    }

    codec.stop()
    codec.release()
    extractor.release()
    mediaInput.close()

    return if (sourceRate == SAMPLE_RATE) {
      pcmBuffer.toShortArray()
    } else {
      resample(pcmBuffer.toShortArray(), sourceRate, SAMPLE_RATE)
    }
  }

  private fun resample(input: ShortArray, fromRate: Int, toRate: Int): ShortArray {
    val ratio = fromRate.toDouble() / toRate
    val outputLength = (input.size / ratio).toInt()
    val output = ShortArray(outputLength)
    for (i in output.indices) {
      val srcPos = i * ratio
      val lo = srcPos.toInt().coerceIn(0, input.size - 1)
      val hi = (lo + 1).coerceIn(0, input.size - 1)
      val frac = srcPos - lo
      output[i] = ((input[lo] * (1 - frac)) + (input[hi] * frac)).toInt().toShort()
    }
    return output
  }
}
