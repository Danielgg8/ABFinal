// app/api/predict/route.ts
import { NextRequest, NextResponse } from "next/server";
import * as tf from "@tensorflow/tfjs";

let model: tf.LayersModel | null = null;
const IMG_SIZE = 64; // tamaño de tu modelo

export async function POST(req: NextRequest) {
  try {
    // cargar modelo si no está cargado
    if (!model) {
      model = await tf.loadLayersModel("/model/model.json");
      console.log("✅ Modelo cargado en API");
    }

    const body = await req.json();
    const pixels = body.pixels as number[][][]; // espera [height][width][3]

    // convertir a tensor y procesar
    const tensor = tf.tensor(pixels)
      .resizeNearestNeighbor([IMG_SIZE, IMG_SIZE])
      .mean(2)         // RGB -> 1 canal
      .expandDims(0)   // batch dimension
      .toFloat();

    const prediction = model.predict(tensor) as tf.Tensor;
    const result = prediction.arraySync() as number[][];

    return NextResponse.json({ result });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: "Error en predicción" }, { status: 500 });
  }
}
