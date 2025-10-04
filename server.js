const express = require("express");
const mongoose = require("mongoose");
const cors = require("cors");
const bodyParser = require("body-parser");
const { spawn } = require("child_process");
const ort = require("onnxruntime-node");

// ================================
// 🔹 MongoDB setup
// ================================
mongoose.connect("mongodb://127.0.0.1:27017/spam_classifier", {
  useNewUrlParser: true,
  useUnifiedTopology: true,
});

const ClassificationSchema = new mongoose.Schema({
  text: String,
  predicted: String,
  corrected: { type: String, default: null },
  created_at: { type: Date, default: Date.now },
  corrected_at: Date,
});

const ClassificationLog = mongoose.model("ClassificationLog", ClassificationSchema);

// ================================
// 🔹 Express app setup
// ================================
const app = express();
app.use(cors());
app.use(bodyParser.json());

// ================================
// 🔹 Load ONNX model
// ================================
let session;

(async () => {
  try {
    session = await ort.InferenceSession.create("./model/spam_classifier.onnx");
    console.log("✅ ONNX model loaded");
  } catch (err) {
    console.error("❌ Failed to load ONNX model:", err);
  }
})();

// Dummy tokenizer (replace with real tokenizer logic)
function tokenize(text) {
  // Example: return fake tensor
  const inputIds = new Array(120).fill(0);
  return new ort.Tensor("int64", BigInt64Array.from(inputIds.map(BigInt)), [1, 120]);
}

// ================================
// 🔹 Routes
// ================================

// Health check
app.get("/health", (req, res) => {
  res.json({ ok: true });
});

// Classify text
app.post("/classify", async (req, res) => {
  try {
    if (!session) return res.status(500).json({ error: "Model not loaded" });

    const { text } = req.body;
    if (!text) return res.status(400).json({ error: "Text is required" });

    const inputTensor = tokenize(text);
    const feeds = { input_ids: inputTensor };

    const results = await session.run(feeds);
    const logits = results.logits.data;

    // Simple argmax classification (replace with softmax if needed)
    const prediction = logits[0] > logits[1] ? "not spam" : "spam";

    // Save to MongoDB
    const log = new ClassificationLog({
      text,
      predicted: prediction,
    });
    await log.save();

    res.json({ text, label: prediction });
  } catch (err) {
    console.error("Classification error:", err);
    res.status(500).json({ error: "Classification failed" });
  }
});

// Get logs
app.get("/logs", async (req, res) => {
  try {
    const limit = parseInt(req.query.limit) || 20;
    const logs = await ClassificationLog.find().sort({ created_at: -1 }).limit(limit);
    res.json(logs);
  } catch (err) {
    res.status(500).json({ error: "Failed to fetch logs" });
  }
});

// Correct classification
app.post("/correct", async (req, res) => {
  try {
    const { id, correct_label } = req.body;
    if (!id || !correct_label)
      return res.status(400).json({ error: "id and correct_label required" });

    await ClassificationLog.findByIdAndUpdate(id, {
      corrected: correct_label,
      corrected_at: new Date(),
    });

    res.json({ success: true });
  } catch (err) {
    res.status(500).json({ error: "Correction failed" });
  }
});

// Trigger retrain
app.post("/trigger_retrain", (req, res) => {
  try {
    const retrain = spawn("python", ["./retrain/retrain.py"], {
      detached: true,
      stdio: "ignore",
    });

    retrain.unref();

    res.json({ started: true, pid: retrain.pid });
  } catch (err) {
    console.error("Retrain error:", err);
    res.status(500).json({ error: "Failed to start retrain" });
  }
});

// ================================
// 🔹 Start server
// ================================
const PORT = 8000;
app.listen(PORT, () => {
  console.log(`🚀 Server running at http://localhost:${PORT}`);
});
