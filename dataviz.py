import streamlit as st
import torch
import torch.nn as nn
# Import your model class definition (if in a separate file, e.g., from models import MyModel)
# Make sure the class definition is identical to the one used for saving


# Define your model class here as well, if not imported
class ModeloTendenciaIBOV(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(ModeloTendenciaIBOV, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


# class MyModel(nn.Module):
#     def __init__(self):
#         super(MyModel, self).__init__()
#         # ... same layers as before ...
#         self.fc = nn.Linear(10, 1)

#     def forward(self, x):
#         # ... same forward pass as before ...
#         return self.fc(x)


# Use st.cache_resource to load the model only once
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_epocas = 23
taxa_aprendizagem = 0.008
num_features = 21
hidden_size = 64
num_layers = 3
output_size = 2


@st.cache_resource
def load_my_model(model_path):
    melhor_modelo = ModeloTendenciaIBOV(
        num_features, hidden_size, num_layers, output_size
    ).to(device)
    melhor_modelo.load_state_dict(torch.load(model_path))
    # Instantiate the model architecture
    model = ModeloTendenciaIBOV(num_features, hidden_size, num_layers, output_size).to(
        device
    )

    # Load the state dict (map_location handles loading across different devices, e.g., from GPU to CPU)
    model.load_state_dict(torch.load(model_path))

    # Set the model to evaluation mode for inference
    model.eval()
    return model


# Load the model
model_path = (
    "melhor_modelo.pth"  # Ensure this file is accessible in your Streamlit environment
)
loaded_model = load_my_model(model_path)

st.title("PyTorch Model Inference with Streamlit")

# Example of how to use the model for inference
user_input = st.slider("Input Feature", min_value=0.0, max_value=10.0, step=0.1)
# ... prepare your input data into a PyTorch tensor ...
# Example dummy input:
seq_len = 10  # por exemplo
input_tensor = torch.randn(1, seq_len, num_features).to(device)


if st.button("Predict"):
    with torch.no_grad():
        window_size = 10  # use o mesmo do notebook
        input_tensor = torch.randn(1, window_size, num_features).to(device)
        prediction = loaded_model(input_tensor)

        classe = torch.argmax(prediction, dim=1).item()

    st.success(f"Classe prevista: {classe}")
