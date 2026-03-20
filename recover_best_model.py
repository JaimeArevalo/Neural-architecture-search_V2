import os
import tensorflow as tf
from tensorflow import keras

# Specify the model to load
model_path = 'results/nas/checkpoints/model_01_0.3997.h5'

try:
    # Load the model
    model = keras.models.load_model(model_path)
    
    # Save the model as best_simple_model.h5
    output_path = 'results/nas/best_simple_model.h5'
    model.save(output_path)
    print(f"Model successfully saved to {output_path}")
    
    # Show model summary
    print("\nModel Summary:")
    model.summary()
    
except Exception as e:
    print(f"Error loading or saving the model: {str(e)}") 