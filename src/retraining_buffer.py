
class RetrainingBuffer:
    """Store recent labeled data for model adaptation."""

    def __init__(self, max_size=100):
        if max_size <= 0:
            raise ValueError("max_size must be greater than zero")

        self.max_size = max_size
        self.data = []

    def add(self, features, label):
        self.data.append((features, label))

        if len(self.data) > self.max_size:
            self.data.pop(0)

    def get_data(self):
        features = [item[0] for item in self.data]
        labels = [item[1] for item in self.data]

        return features, labels

    def clear(self):
        self.data.clear()

    def size(self):
        return len(self.data)
