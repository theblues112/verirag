class MultilingualNLI:
    def __init__(self, model_id, revision=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()
        mapping = self.model.config.id2label
        self.labels = {str(label).lower(): int(index) for index, label in mapping.items()}
        if not {"entailment", "contradiction", "neutral"} <= self.labels.keys():
            raise ValueError("The NLI model must expose entailment, contradiction and neutral labels")
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def score(self, pairs):
        import torch

        premises, claims = zip(*pairs)
        inputs = self.tokenizer(list(premises), list(claims), return_tensors="pt",
                                padding=True, truncation="only_first", max_length=512)
        with torch.inference_mode():
            probabilities = self.model(**inputs).logits.softmax(dim=-1).tolist()
        return [{label: row[index] for label, index in self.labels.items()} for row in probabilities]
