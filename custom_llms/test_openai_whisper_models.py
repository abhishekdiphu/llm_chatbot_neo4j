import whisper


class WhisperAudiotranscriber:
    def __init__(self, model_name="tiny"):
        self.model = whisper.load_model(model_name)
        self.audio_listend = None
        self.transcribed_text = None

    def load(self, audio_path = None):
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        self.audio_listend = audio
    def audio_to_mel(self):
        if self.audio_listend is None:
            raise ValueError("No audio loaded. Please call transcribe() first.")
        mel = whisper.log_mel_spectrogram(self.audio_listend, n_mels=self.model.dims.n_mels).to(self.model.device)
        return mel

    def transcribe(self):
        if self.audio_listend is None:
            raise ValueError("No audio loaded. Please call load_audio() first.")
        mel = self.audio_to_mel()
        _, probs = self.model.detect_language(mel)
        detected_language = max(probs, key=probs.get)
        print(f"Detected language: {detected_language}")

        if detected_language != "en":
            text = f"Warning: Detected language is {detected_language}, but expected English."
            self.transcribed_text = text
            return  self.transcribed_text 
        else:
            options = whisper.DecodingOptions()
            result = whisper.decode(self.model, mel, options)
            self.transcribed_text = result.text
            print(f"Transcribed text: {self.transcribed_text}")
            return self.transcribed_text

if __name__ == "__main__":
    transcriber = WhisperAudiotranscriber(model_name="tiny")
    transcriber.load(audio_path="./whisper/data/audio_english_01.mp3")
    transcribed_text = transcriber.transcribe()
    print(f"Final Transcribed Text: {transcribed_text}")
        

