package org.thoughtcrime.securesms.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import io.reactivex.rxjava3.core.Single
import io.reactivex.rxjava3.schedulers.Schedulers
import org.signal.core.util.logging.Log
import org.thoughtcrime.securesms.media.DecryptableUriMediaInput
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.net.URL
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.zip.ZipInputStream

/**
 * Manages on-device speech-to-text transcription for voice notes using Vosk.
 *
 * The Vosk model (~50 MB) is downloaded once from the alphacephei CDN into the
 * app's private files directory and reused thereafter. All processing is local;
 * no audio ever leaves the device.
 *
 * Transcription results are cached in memory for the lifetime of the process.
 */
object VoiceNoteTranscriptionRepository {

  private val TAG = Log.tag(VoiceNoteTranscriptionRepository::class.java)

  private const val MODEL_URL =
    "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
  private const val MODEL_DIR_NAME = "vosk-model-small-en-us-0.15"
  private const val SAMPLE_RATE = 16000

  @Volatile private var model: Model? = null
  private val cache = ConcurrentHashMap<Uri, String>()

  /**
   * Returns a cached transcription if available, otherwise decodes the audio and
   * runs Vosk inference. Emits a single [String] on an IO thread.
   *
   * @param context Application context.
   * @param uri     URI of the voice note attachment (decryptable via [DecryptableUriMediaInput]).
   * @param onModelDownloadProgress Callback invoked with 0..100 during model download.
   */
  fun transcribe(
    context: Context,
    uri: Uri,
    onModelDownloadProgress: (Int) -> Unit = {}
  ): Single<String> {
    return Single.fromCallable {
      cache[uri] ?: run {
        val text = doTranscribe(context, uri, onModelDownloadProgress)
        cache[uri] = text
        text
      }
    }.subscribeOn(Schedulers.io())
  }

  /** Java-friendly overload without a progress callback. */
  @JvmStatic
  fun transcribe(context: Context, uri: Uri): Single<String> = transcribe(context, uri) {}

  private fun doTranscribe(
    context: Context,
    uri: Uri,
    onProgress: (Int) -> Unit
  ): String {
    val voskModel = getOrLoadModel(context.applicationContext, onProgress)
    val pcm = decodeToPcm(context.applicationContext, uri)
    return runRecognizer(voskModel, pcm)
  }

  @Synchronized
  private fun getOrLoadModel(context: Context, onProgress: (Int) -> Unit): Model {
    model?.let { return it }

    val modelDir = File(context.filesDir, MODEL_DIR_NAME)
    if (!modelDir.exists()) {
      downloadAndExtractModel(context, onProgress)
    }

    return Model(modelDir.absolutePath).also { model = it }
  }

  private fun downloadAndExtractModel(context: Context, onProgress: (Int) -> Unit) {
    Log.i(TAG, "Downloading Vosk model...")
    val connection = URL(MODEL_URL).openConnection()
    connection.connect()
    val totalBytes = connection.contentLength.toLong()

    val tmpZip = File(context.filesDir, "vosk-model.zip.tmp")
    var bytesRead = 0L

    connection.getInputStream().use { input ->
      tmpZip.outputStream().use { output ->
        val buf = ByteArray(8192)
        var n: Int
        while (input.read(buf).also { n = it } != -1) {
          output.write(buf, 0, n)
          bytesRead += n
          if (totalBytes > 0) {
            onProgress((bytesRead * 100 / totalBytes).toInt())
          }
        }
      }
    }

    Log.i(TAG, "Extracting Vosk model...")
    ZipInputStream(tmpZip.inputStream()).use { zip ->
      var entry = zip.nextEntry
      while (entry != null) {
        val outFile = File(context.filesDir, entry.name)
        if (entry.isDirectory) {
          outFile.mkdirs()
        } else {
          outFile.parentFile?.mkdirs()
          outFile.outputStream().use { zip.copyTo(it) }
        }
        zip.closeEntry()
        entry = zip.nextEntry
      }
    }

    tmpZip.delete()
    Log.i(TAG, "Vosk model ready at ${File(context.filesDir, MODEL_DIR_NAME).absolutePath}")
  }

  /**
   * Decodes the voice note to PCM 16-bit 16kHz mono using [MediaExtractor] + [MediaCodec],
   * resampling to 16 kHz as needed. Returns the raw samples as a [ShortArray].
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
            // Mix down to mono if stereo
            val sample = outBuf.short
            if (channels > 1) {
              repeat(channels - 1) { outBuf.short } // skip extra channels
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

    // Resample to 16 kHz if the source sample rate differs
    return if (sourceRate == SAMPLE_RATE) {
      pcmBuffer.toShortArray()
    } else {
      resample(pcmBuffer.toShortArray(), sourceRate, SAMPLE_RATE)
    }
  }

  /** Linear interpolation resampler (sufficient quality for speech). */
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

  private fun runRecognizer(voskModel: Model, pcm: ShortArray): String {
    val rec = Recognizer(voskModel, SAMPLE_RATE.toFloat())
    rec.setMaxAlternatives(0)
    rec.setWords(false)

    val bytes = ByteArray(pcm.size * 2)
    for (i in pcm.indices) {
      bytes[i * 2] = (pcm[i].toInt() and 0xFF).toByte()
      bytes[i * 2 + 1] = (pcm[i].toInt() shr 8 and 0xFF).toByte()
    }

    rec.acceptWaveForm(bytes, bytes.size)
    val result = rec.finalResult
    rec.close()

    // Vosk returns JSON: {"text": "hello world"}
    return extractText(result)
  }

  private fun extractText(voskJson: String): String {
    val match = Regex(""""text"\s*:\s*"([^"]*)"""").find(voskJson)
    return match?.groupValues?.getOrNull(1)?.trim() ?: ""
  }
}
