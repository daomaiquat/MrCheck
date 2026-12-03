import spacy


class NERExtractor:
    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self.nlp = None

    def load_model(self):
        if self.nlp is not None:
            return

        self.nlp = spacy.load(self.model_name)

    def extract(self, text: str) -> list[dict]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text.strip():
            return []

        self.load_model()
        doc = self.nlp(text)

        return [
            {
                "text": entity.text,
                "label": entity.label_,
                "start": entity.start_char,
                "end": entity.end_char,
            }
            for entity in doc.ents
        ]

    def extract_batch(self, texts: list[str]) -> list[list[dict]]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All items in texts must be strings")

        if not texts:
            return []

        self.load_model()

        docs = self.nlp.pipe(texts)

        return [
            [
                {
                    "text": entity.text,
                    "label": entity.label_,
                    "start": entity.start_char,
                    "end": entity.end_char,
                }
                for entity in doc.ents
            ]
            for doc in docs
        ]