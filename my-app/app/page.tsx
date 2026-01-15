"use client";

import { useState } from "react";
import * as tf from "@tensorflow/tfjs"; // Graph model

export default function Home() {
  const [model, setModel] = useState<tf.GraphModel | null>(null);
  const [prediction, setPrediction] = useState<string>("");
  const [selectedImage, setSelectedImage] = useState<string | null>(null);

  const loadModel = async () => {
    try {
      const m = await tf.loadGraphModel("/model/model.json");
      setModel(m);
      alert("Modelo cargado correctamente");
    } catch (err) {
      console.error("Error cargando el modelo:", err);
      alert("Error cargando el modelo ");
    }
  };

  const predictImage = async (file: File) => {
    if (!model) return alert("Primero carga el modelo");

    // Mostrar preview
    const imageURL = URL.createObjectURL(file);
    setSelectedImage(imageURL);

    const img = document.createElement("img");
    img.src = imageURL;
    img.onload = async () => {
      const tensor = tf.browser
        .fromPixels(img, 1) // 1 canal porque tu modelo fue entrenado en 64x64x1
        .resizeNearestNeighbor([64, 64])
        .expandDims(0)
        .toFloat()
        .div(255.0); // normalización

      console.log("Tensor min:", tensor.min().dataSync()[0]);
console.log("Tensor max:", tensor.max().dataSync()[0]);
console.log("Tensor shape:", tensor.shape);
const pred = model.predict(tensor) as tf.Tensor;
const result = (await pred.array()) as number[][];
console.log("Predicción cruda:", result);
console.log("Clase 0:", result[0][0], "Clase 1:", result[0][1]);

      setPrediction(result[0][0] > result[0][1] ? "Open Eyes" : "Closed Eyes");

    };
  };

  return (
    <div className="flex flex-col items-center gap-6 p-10 bg-gray-100 min-h-screen">
      <h1 className="text-3xl font-bold text-gray-800 mb-4">Detector de Ojos</h1>

      <button
        onClick={loadModel}
        className="bg-green-500 hover:bg-green-600 text-white font-semibold px-6 py-3 rounded-lg shadow transition"
      >
        Cargar Modelo
      </button>

      <label className="mt-4">
        <input
          type="file"
          accept="image/*"
          onChange={(e) => e.target.files && predictImage(e.target.files[0])}
          className="hidden"
        />
        <span className="cursor-pointer inline-block bg-blue-500 hover:bg-blue-600 text-white font-semibold px-6 py-3 rounded-lg shadow transition">
          Seleccionar Imagen
        </span>
      </label>

      {selectedImage && (
        <div className="mt-6">
          <p className="text-gray-700 font-medium mb-2">Preview:</p>
          <img
            src={selectedImage}
            alt="Imagen seleccionada"
            className="w-64 h-64 object-contain border border-gray-300 rounded-lg shadow"
          />
        </div>
      )}

      {prediction && (
        <p className="mt-6 text-xl font-semibold text-gray-700">
          Predicción: <span className="text-green-600">{prediction}</span>
        </p>
      )}
    </div>
  );
}
