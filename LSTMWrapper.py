class LSTMWrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        X = X.reshape((X.shape[0], 30, 22))  # Reshape back to (samples, timesteps, features)
        return self.model.predict(X)