# Signal Android

This is a personal fork of Signal where I can add features I want, but that I am also too lazy to polish and contribute back.

## Speech-to-Text

This branch adds on-device speech-to-text transcription for voice notes using the Whisper tiny model via sherpa-onnx. Key changes:

- **New dependency**: Added `sherpa-onnx-android` library for local speech recognition
- **VoiceNoteTranscriptionRepository**: New Kotlin object that handles Whisper model downloads (from HuggingFace) and audio transcription entirely on-device
- **Database changes**: Added `transcription` field to `AttachmentTable` and `DatabaseAttachment` for storing transcribed text
- **AudioView updates**: Added UI elements (transcribe button and text display) to show/hide transcriptions for voice notes
- **Debug build**: Added custom red launcher icon and "Signal Dev" app name for development builds
- **HuggingFace integration**: Requires `huggingface.token` in `local.properties` to download the Whisper model (~97 MB)

The feature downloads model files (~97 MB total) once from HuggingFace into the app's private storage, then performs all transcription locally without sending audio anywhere.

## License

Copyright 2013-2025 Signal Messenger, LLC

Licensed under the GNU AGPLv3: https://www.gnu.org/licenses/agpl-3.0.html

Google Play and the Google Play logo are trademarks of Google LLC.
