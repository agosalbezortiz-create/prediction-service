const ort = require("onnxruntime-node");
const path = require("path");
const fs = require("fs");
const Prediction = require("../models/prediction.model");

const modelPath = path.join(__dirname, "../../modelo/modelo.onnx");
const normPath = path.join(__dirname, "../../modelo/normalizacion.json");

const norm = JSON.parse(fs.readFileSync(normPath, "utf8"));

let session = null;

async function initModel() {
    session = await ort.InferenceSession.create(modelPath);
    console.log("Modelo ONNX cargado correctamente");
}

function isReady() {
    return session !== null;
}

function getFeatures() {
    return norm.features;
}

async function predict(features, meta = {}) {
    if (!isReady()) {
        const error = new Error("Modelo no inicializado");
        error.status = 503;
        throw error;
    }

    if (
        !Array.isArray(features) ||
        features.length !== norm.mean.length ||
        !features.every(v => typeof v === "number" && Number.isFinite(v))
    ) {
        const error = new Error(
            `Se esperan ${norm.mean.length} valores numéricos`
        );
        error.status = 400;
        throw error;
    }

    const inicio = performance.now();

    const datos = features.map((valor, i) =>
        (valor - norm.mean[i]) / norm.scale[i]
    );

    const tensor = new ort.Tensor(
        "float32",
        Float32Array.from(datos),
        [1, datos.length]
    );

    const resultado = await session.run({
        [session.inputNames[0]]: tensor
    });

    const prediction = Number(
        resultado[session.outputNames[0]].data[0]
    );

    const latencyMs = Number(
        (performance.now() - inicio).toFixed(2)
    );

    const savedPrediction = await Prediction.create({
        dataId: meta.dataId || null,
        features,
        prediction,
        featureCount: features.length,
        source: meta.source || null,
        correlationId: meta.correlationId || null,
        latencyMs
    });

    return {
        predictionId: savedPrediction._id,
        prediction,
        timestamp: savedPrediction.timestamp,
        latencyMs
    };
}

module.exports = {
    initModel,
    isReady,
    getFeatures,
    predict
};