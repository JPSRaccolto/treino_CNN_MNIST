# -*- coding: utf-8 -*-

import numpy as np
from PIL import Image
import tflite_runtime.interpreter as tflite

MODEL_PATH = "model_mnist_int8.tflite"
IMAGE_PATH = "imagem_teste.png"

def preprocess_image(image_path, input_shape):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((input_shape[1], input_shape[2]))
    img_np = np.array(img, dtype=np.float32)
    img_np = img_np / 255.0
    img_np = np.expand_dims(img_np, axis=0)
    return img_np

interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Entrada:", input_details)
print("Saida:", output_details)

input_shape = input_details[0]['shape']

input_data = preprocess_image(IMAGE_PATH, input_shape)

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

output_data = interpreter.get_tensor(output_details[0]['index'])
pred = np.argmax(output_data)

print("\n====================")
print(" Resultado da inferencia")
print("====================")
print("Classe predita:", pred)
print("====================")
