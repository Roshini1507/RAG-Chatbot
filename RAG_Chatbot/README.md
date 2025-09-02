
# RAG Chatbot (LLaMA + Pinecone + Streamlit)

This project demonstrates Retrieval-Augmented Generation (RAG) using:
- LLaMA (via Ollama) as the LLM
- Pinecone for vector storage
- OpenAI (or HuggingFace) embeddings
- Streamlit for the chatbot UI
- LangChain for orchestration

## Setup

1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set your keys:
   - `PINECONE_API_KEY`
   - `PINECONE_ENVIRONMENT`
   - `OPENAI_API_KEY` (if using OpenAI embeddings)

3. Add PDFs to the `docs/` folder.

4. Ingest documents:
   ```bash
   python ingest.py
   ```

5. Run the chatbot UI:
   ```bash
   streamlit run app.py
   ```

## Notes
- Requires Ollama installed and a LLaMA model pulled, e.g.:
  ```bash
  ollama pull llama2
  ```
- Swap `OpenAIEmbeddings` in `utils.py` with `HuggingFaceEmbeddings` if you want local embeddings.
