# chatbot.py — 100% WORKING FINAL VERSION (November 2025)
import os
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings      # ← FIXED
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Your key
os.environ["GOOGLE_API_KEY"] = "AIzaSyAZvgFuAJN40UMXevPxupmYExvjyXIwXfs"

def main():
    print("\nYouTube RAG Chatbot — Powered by Google Gemini\n")
    url = input("Enter YouTube URL: ").strip()
    if not url:
        print("No URL!")
        return

    try:
        print("Loading transcript...")
        loader = YoutubeLoader.from_youtube_url(url, add_video_info=False)
        docs = loader.load()
        if not docs or not docs[0].page_content.strip():
            print("No transcript!")
            return
        print(f"Transcript loaded ({len(docs[0].page_content):,} chars)")

        print("Building vector database...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")   # ← FIXED
        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        print("Starting Gemini...")
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)

        prompt = ChatPromptTemplate.from_template(
            "Answer only from this transcript:\n{context}\n\nQuestion: {input}\nAnswer:"
        )
        question_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_chain)

        print("\nREADY! Ask anything (type 'exit' to quit)\n")
        while True:
            q = input("You: ").strip()
            if q.lower() in ["exit", "quit", "bye", "stop"]:
                print("Bye!")
                break
            if not q: continue
            print("Gemini thinking...")
            result = rag_chain.invoke({"input": q})
            print(f"Gemini: {result['answer']}\n")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()