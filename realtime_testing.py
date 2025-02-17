import time
import logging

class RealTimeTester:
    def __init__(self, model, symbol):
        """
        Initialize the RealTimeTester with a model and stock symbol.
        """
        self.model = model
        self.symbol = symbol
        self.correct_predictions = 0  # Count of correct predictions
        self.total_predictions = 0    # Total predictions made

    def make_predictions(self):
        """
        Make a prediction using the model and compare it to the actual market outcome.
        """
        suggestion, risk_level = predict_and_assess_risk(self.model, self.symbol)
        if suggestion is None:
            logging.warning(f"Prediction failed for {self.symbol}. Skipping.")
            return False

        # Fetch real-time data for the actual outcome
        data = fetch_real_time_data(self.symbol)
        if data is None or len(data) <= 1:
            logging.warning(f"Not enough data to compare prediction for {self.symbol}.")
            return False

        # Check the actual outcome based on market movement
        actual_outcome = 'Buy' if data['Close'].iloc[-1] > data['Close'].iloc[-2] else 'Sell'

        # Compare the model's suggestion with the actual outcome
        if suggestion == actual_outcome:
            self.correct_predictions += 1
            logging.info(f"Prediction was correct! Suggested: {suggestion}, Actual: {actual_outcome}.")
            return True
        else:
            logging.error(f"Prediction was incorrect. Suggested: {suggestion}, Actual: {actual_outcome}.")
            return False

    def evaluate_efficiency(self):
        """
        Calculate the efficiency (accuracy) of the model based on correct predictions.
        """
        if self.total_predictions == 0:
            logging.warning("No predictions made yet. Efficiency cannot be calculated.")
            return 0.0
        efficiency = (self.correct_predictions / self.total_predictions) * 100
        logging.info(f"Model efficiency: {efficiency:.2f}% based on {self.total_predictions} predictions.")
        return efficiency

    def run_real_time_testing(self, num_predictions=10, sleep_interval=60):
        """
        Run real-time testing for the given number of predictions.
        It will make predictions, evaluate them, and calculate efficiency.
        """
        logging.info(f"Starting real-time testing for {self.symbol}.")
        for i in range(num_predictions):
            self.total_predictions += 1
            success = self.make_predictions()
            if not success:
                logging.warning(f"Prediction {i + 1} failed. Skipping efficiency calculation.")
            time.sleep(sleep_interval)  # Sleep for a specified interval between predictions

        # After all predictions, calculate and return the efficiency
        efficiency = self.evaluate_efficiency()
        logging.info(f"Real-time testing completed for {self.symbol}. Efficiency: {efficiency:.2f}%")
        return efficiency

