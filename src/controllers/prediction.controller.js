const predictionService = require("../services/prediction.service");

// Comprobar el estado del servicio
function health(req, res) {
    res.status(200).json({
        status: "ok",
        service: "prediction-service"
    });
}

// Comprobar si el modelo está cargado
function ready(req, res) {
    res.status(predictionService.isReady() ? 200 : 503).json({
        ready: predictionService.isReady()
    });
}

// Consultar características
function getFeatures(req, res) {
    res.json({
        features: predictionService.getFeatures()
    });
}

// Procesar petición de predicción
async function predict(req, res) {
    try {
        const { features, ...meta } = req.body || {};

        const result = await predictionService.predict(features, meta);

        res.status(201).json(result);

    } catch (error) {
        console.error(error);

        res.status(error.status || 500).json({
            error: error.status === 400
                ? error.message
                : "Error al ejecutar la predicción"
        });
    }
}

module.exports = {
    health,
    ready,
    getFeatures,
    predict
};