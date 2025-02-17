import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Define the neural network model (similar to the one used for training)
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# Load the pretrained model
def load_model(model_path):
    model = NeuralNetwork()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

# Predict the number in the image
def predict_image(image_path, model):
    # Preprocess the image
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # Ensure the image is grayscale
        transforms.Resize((28, 28)),  # Resize the image to 28x28
        transforms.ToTensor(),  # Convert to tensor
        transforms.Normalize((0.5,), (0.5,))  # Normalize to match training data
    ])

    # Load and transform the image
    image = Image.open(image_path)
    image = transform(image).unsqueeze(0)  # Add batch dimension

    # Predict
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()

if __name__ == "__main__":
    # Path to your pretrained model
    model_path = "C:/Users/secret mode/Desktop/jsscript/new/mnist_model.pth"  # Replace with your model file path

    # Path to the input image
    image_path = "C:/Users/secret mode/Downloads/numberee.png"  # Replace with your input image file path

    # Load the model and predict
    model = load_model(model_path)
    prediction = predict_image(image_path, model)

    print(f"The predicted number is: {prediction}")
