import dotenv from "dotenv";
dotenv.config({ override: true });
import express from "express";
import cors from "cors";
import pkg from "pg";
import { createClient } from "redis";
import { ChromaClient } from "chromadb";
import { HfInference } from "@huggingface/inference";

const { Pool } = pkg;

// Log confirmation that .env loaded correctly
console.log("ENV NOW LOADED:");
console.log(" → DB_USER =", process.env.DB_USER);
console.log(" → DB_HOST =", process.env.DB_HOST);
console.log(" → DB_NAME =", process.env.DB_NAME);

const app = express();
app.use(express.json());
app.use(cors());

// ==================== DATABASE CONNECTIONS ====================

// PostgreSQL connection
const dbConfig = {
  user: process.env.DB_USER,
  host: process.env.DB_HOST,
  database: process.env.DB_NAME,
  password: process.env.DB_PASSWORD || "",
  port: process.env.DB_PORT || 5432,
};

console.log("📊 DB Config being used:");
console.log(" → user:", dbConfig.user);
console.log(" → host:", dbConfig.host);
console.log(" → database:", dbConfig.database);
console.log(" → port:", dbConfig.port);
console.log(" → password set:", !!dbConfig.password);

const db = new Pool(dbConfig);

// Test PostgreSQL connection
db.connect((err, client, release) => {
  if (err) {
    console.error("❌ PostgreSQL connection error:", err.message);
  } else {
    console.log("✅ PostgreSQL connected successfully");
    release();
  }
});

// Redis connection
const redis = createClient({
  url: process.env.REDIS_URL || "redis://localhost:6379",
});

redis.on("error", (err) => console.error("❌ Redis Client Error:", err));
redis.on("connect", () => console.log("✅ Redis connected successfully"));

// Connect to Redis
await redis.connect();

// Chroma Vector DB connection
const chromaClient = new ChromaClient({
  path: process.env.CHROMA_URL || "http://localhost:8000",
});

let collection;
try {
  // Try to get or create collection
  collection = await chromaClient.getOrCreateCollection({
    name: "chat_messages",
    metadata: { description: "Chat message embeddings for semantic search" },
  });
  console.log("✅ Chroma Vector DB connected successfully");
} catch (err) {
  console.log("⚠️  Chroma not available (optional) - continuing without vector search");
  collection = null;
}

// Hugging Face AI client
const hf = new HfInference(process.env.HUGGINGFACE_API_KEY);

// Track routes manually
const routes = [];

// ==================== UTILITY FUNCTIONS ====================

// Generate embeddings for semantic search
async function generateEmbedding(text) {
  if (!collection) return null;
  
  try {
    const response = await hf.featureExtraction({
      model: "sentence-transformers/all-MiniLM-L6-v2",
      inputs: text,
    });
    return response;
  } catch (err) {
    console.error("Error generating embedding:", err);
    return null;
  }
}

// Store message in vector DB
async function storeEmbedding(messageId, userMessage, aiResponse) {
  if (!collection) return;
  
  try {
    const embedding = await generateEmbedding(userMessage);
    if (embedding) {
      await collection.add({
        ids: [`msg_${messageId}`],
        embeddings: [embedding],
        metadatas: [{ 
          message_id: messageId, 
          user_message: userMessage,
          ai_response: aiResponse,
          timestamp: new Date().toISOString()
        }],
      });
      console.log(`📊 Stored embedding for message ${messageId}`);
    }
  } catch (err) {
    console.error("Error storing embedding:", err);
  }
}

// Search similar messages using vector DB
async function findSimilarMessages(query, limit = 3) {
  if (!collection) return [];
  
  try {
    const queryEmbedding = await generateEmbedding(query);
    if (!queryEmbedding) return [];
    
    const results = await collection.query({
      queryEmbeddings: [queryEmbedding],
      nResults: limit,
    });
    
    return results.metadatas[0] || [];
  } catch (err) {
    console.error("Error searching similar messages:", err);
    return [];
  }
}

// Get AI response from Hugging Face
// Simple rule-based AI response (no API needed)

async function getAIResponse(userMessage, context = []) {
  const lowerMessage = userMessage.toLowerCase();
  
  // Simple keyword-based responses
  if (lowerMessage.includes('hello') || lowerMessage.includes('hi')) {
    return 'Hello! How can I assist you today?';
  }
  
  if (lowerMessage.includes('how are you')) {
    return "I'm doing great! Thanks for asking. How can I help you?";
  }
  
  if (lowerMessage.includes('weather')) {
    return "I don't have access to real-time weather data, but you can check your local weather app!";
  }
  
  if (lowerMessage.includes('name')) {
    return "I'm your AI assistant! You can call me whatever you'd like.";
  }
  
  if (lowerMessage.includes('thank')) {
    return "You're welcome! Happy to help!";
  }
  
  // Check context for continuity
  if (context.length > 0) {
    return `I remember we were discussing: "${context[0].user_message}". Regarding your question about "${userMessage}", I can help you with that!`;
  }
  
  // Default response
  return `I heard you say: "${userMessage}". I'm a simple AI assistant. To get smarter responses, add a Hugging Face API key to your .env file!`;
}

// ==================== BASIC ROUTES ====================

// Basic test route
app.get("/", (req, res) => {
  res.send("AI Chat Backend is working! 🤖");
});
routes.push("GET /");

// DB test
app.get("/test-db", async (req, res) => {
  try {
    const result = await db.query("SELECT NOW(), current_user, current_database()");
    res.json({ 
      success: true, 
      time: result.rows[0].now,
      user: result.rows[0].current_user,
      database: result.rows[0].current_database
    });
  } catch (err) {
    console.error("❌ Database error:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("GET /test-db");

// Redis test
app.get("/test-redis", async (req, res) => {
  try {
    await redis.set("test_key", "Hello Redis!");
    const value = await redis.get("test_key");
    res.json({ success: true, redis_value: value });
  } catch (err) {
    console.error("❌ Redis error:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("GET /test-redis");

// ==================== TODO ROUTES (Existing) ====================

app.get("/api/todos", async (req, res) => {
  try {
    const result = await db.query("SELECT * FROM todos ORDER BY created_at DESC");
    res.json({ success: true, data: result.rows });
  } catch (err) {
    console.error("Error fetching todos:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("GET /api/todos");

app.get("/api/todos/:id", async (req, res) => {
  try {
    const { id } = req.params;
    const result = await db.query("SELECT * FROM todos WHERE id = $1", [id]);
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, error: "Todo not found" });
    }
    res.json({ success: true, data: result.rows[0] });
  } catch (err) {
    console.error("Error fetching todo:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("GET /api/todos/:id");

app.post("/api/todos", async (req, res) => {
  try {
    const { title } = req.body;
    if (!title || title.trim() === "") {
      return res.status(400).json({ success: false, error: "Title is required" });
    }
    const result = await db.query(
      "INSERT INTO todos (title) VALUES ($1) RETURNING *",
      [title.trim()]
    );
    res.status(201).json({ success: true, data: result.rows[0] });
  } catch (err) {
    console.error("Error creating todo:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("POST /api/todos");

app.put("/api/todos/:id", async (req, res) => {
  try {
    const { id } = req.params;
    const { completed, title } = req.body;
    let query, params;
    if (completed !== undefined) {
      query = "UPDATE todos SET completed = $1 WHERE id = $2 RETURNING *";
      params = [completed, id];
    } else if (title !== undefined) {
      query = "UPDATE todos SET title = $1 WHERE id = $2 RETURNING *";
      params = [title.trim(), id];
    } else {
      return res.status(400).json({ success: false, error: "No fields to update" });
    }
    const result = await db.query(query, params);
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, error: "Todo not found" });
    }
    res.json({ success: true, data: result.rows[0] });
  } catch (err) {
    console.error("Error updating todo:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("PUT /api/todos/:id");

app.delete("/api/todos/:id", async (req, res) => {
  try {
    const { id } = req.params;
    const result = await db.query("DELETE FROM todos WHERE id = $1 RETURNING *", [id]);
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, error: "Todo not found" });
    }
    res.json({ success: true, message: "Todo deleted", data: result.rows[0] });
  } catch (err) {
    console.error("Error deleting todo:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("DELETE /api/todos/:id");

// ==================== AI CHAT ROUTES ====================

// GET all chat messages
app.get("/api/chat/messages", async (req, res) => {
  try {
    // Try Redis cache first
    const cached = await redis.get("chat:all_messages");
    if (cached) {
      console.log("📦 Returning cached messages");
      return res.json({ success: true, data: JSON.parse(cached), from_cache: true });
    }
    
    // If not cached, get from PostgreSQL
    const result = await db.query(
      "SELECT * FROM messages ORDER BY created_at DESC LIMIT 50"
    );
    
    // Cache for 30 seconds
    await redis.setEx("chat:all_messages", 30, JSON.stringify(result.rows));
    
    res.json({ success: true, data: result.rows, from_cache: false });
  } catch (err) {
    console.error("Error fetching messages:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("GET /api/chat/messages");

// POST new chat message with AI response
app.post("/api/chat/send", async (req, res) => {
  try {
    const { message } = req.body;
    
    if (!message || message.trim() === "") {
      return res.status(400).json({ success: false, error: "Message is required" });
    }
    
    console.log("💬 User message:", message);
    
    // Find similar past messages for context
    const similarMessages = await findSimilarMessages(message, 3);
    console.log(`🔍 Found ${similarMessages.length} similar messages for context`);
    
    // Get AI response with context
    const aiResponse = await getAIResponse(message, similarMessages);
    console.log("🤖 AI response:", aiResponse);
    
    // Store in PostgreSQL
    const result = await db.query(
      "INSERT INTO messages (user_message, ai_response) VALUES ($1, $2) RETURNING *",
      [message.trim(), aiResponse]
    );
    
    const newMessage = result.rows[0];
    
    // Store embedding in Chroma (async, don't wait)
    storeEmbedding(newMessage.id, message.trim(), aiResponse);
    
    // Invalidate cache
    await redis.del("chat:all_messages");
    
    res.status(201).json({ 
      success: true, 
      data: newMessage,
      context_used: similarMessages.length > 0
    });
  } catch (err) {
    console.error("Error processing chat message:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("POST /api/chat/send");

// Search chat history (semantic search)
app.post("/api/chat/search", async (req, res) => {
  try {
    const { query } = req.body;
    
    if (!query || query.trim() === "") {
      return res.status(400).json({ success: false, error: "Search query is required" });
    }
    
    console.log("🔍 Searching for:", query);
    
    const similarMessages = await findSimilarMessages(query, 10);
    
    res.json({ 
      success: true, 
      data: similarMessages,
      count: similarMessages.length
    });
  } catch (err) {
    console.error("Error searching messages:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("POST /api/chat/search");

// DELETE chat message
app.delete("/api/chat/messages/:id", async (req, res) => {
  try {
    const { id } = req.params;
    const result = await db.query(
      "DELETE FROM messages WHERE id = $1 RETURNING *",
      [id]
    );
    
    if (result.rows.length === 0) {
      return res.status(404).json({ success: false, error: "Message not found" });
    }
    
    // Invalidate cache
    await redis.del("chat:all_messages");
    
    res.json({ success: true, message: "Message deleted", data: result.rows[0] });
  } catch (err) {
    console.error("Error deleting message:", err);
    res.status(500).json({ success: false, error: err.message });
  }
});
routes.push("DELETE /api/chat/messages/:id");

// ==================== SERVER START ====================

const port = 3000;
app.listen(port, "0.0.0.0", () => {
  console.log(`🚀 Server running on port ${port}`);
  console.log("📌 Loaded routes:");
  routes.forEach(route => console.log(` → ${route}`));
});