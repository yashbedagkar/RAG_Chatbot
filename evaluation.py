"""
evaluation.py — RAG Evaluation Script using RAGAS

Evaluates chatbot performance using:
- Faithfulness
- Context Precision
- Context Recall
and verifies whether the retriever returns relevant contexts.
"""

import os
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import Faithfulness, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from langchain_google_genai import GoogleGenerativeAI
from retriever import load_retriever
from chatbot import build_chatbot
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

# -------------------- Setup --------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Initialize LLM for RAGAS evaluation
llm_gemini = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
ragas_llm = LangchainLLMWrapper(llm_gemini)

# RAGAS metrics
faithfulness = Faithfulness()
context_precision = ContextPrecision()
context_recall = ContextRecall()

# Load retriever and chatbot
retriever = load_retriever(index_name="budget_faiss_index", k=6)
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
main_chain = build_chatbot(memory)

# -------------------- Evaluation Dataset --------------------
questions = [
    "What is the total estimated expenditure for 2024–25?",
    "What is the estimated fiscal deficit for 2024–25 as a percentage of GDP?",
    "How many high-yielding and climate-resilient crop varieties will be released in 2024–25?",
    "How many farmers will be initiated into natural farming in the next two years?",
    "What is the central outlay for the Prime Minister’s package of employment and skilling schemes for youth?",
    "What is the estimated fiscal deficit for 2025–26?",
    "What are the total receipts and expenditure estimated for 2025–26 (excluding borrowings)?",
    "How many districts will be covered under the Prime Minister Dhan-Dhaanya Krishi Yojana?",
    "What is the new income tax exemption limit under the new regime for FY 2025–26?",
    "How many life-saving medicines have been added to the fully exempted list from Basic Customs Duty in Budget 2025–26?",
]

ground_truth = [
    "The total expenditure for 2024–25 is estimated at ₹48.21 lakh crore.",
    "The fiscal deficit for 2024–25 is estimated at 4.9% of GDP.",
    "109 high-yielding and climate-resilient varieties of 32 field and horticulture crops will be released.",
    "One crore farmers will be initiated into natural farming over the next two years.",
    "The package has a central outlay of ₹2 lakh crore to benefit 4.1 crore youth over five years.",
    "The fiscal deficit for 2025–26 is estimated to be 4.4% of GDP.",
    "Total receipts other than borrowings are ₹34.96 lakh crore, and total expenditure is ₹50.65 lakh crore.",
    "The programme will cover 100 districts with low productivity and moderate crop intensity.",
    "No income tax is payable up to ₹12 lakh under the new regime, or ₹12.75 lakh for salaried taxpayers.",
    "36 life-saving drugs and medicines have been added to the fully exempted list from Basic Customs Duty.",
]

# -------------------- Context Verification & RAGAS Evaluation --------------------
answers, contexts = [], []

for q in questions:
    print(f"\n🔍 Evaluating question: {q}")

    # Get chatbot-generated answer
    result = main_chain.invoke({"question": q})
    answers.append(result)

    # Retrieve documents
    docs = retriever.invoke(q)

    if not docs:
        print(f"⚠️ No context retrieved for: {q}")
        context_texts = []
    else:
        print(f"✅ Retrieved {len(docs)} documents.")
        for i, d in enumerate(docs[:2]):  # preview top 2 docs
            year = d.metadata.get("year", "?")
            snippet = d.page_content[:150].replace("\n", " ")
            print(f"   • [Doc {i+1}] {year}: {snippet}...")

        context_texts = [d.page_content[:1000] for d in docs]

    contexts.append(context_texts)

# -------------------- Build RAGAS Dataset --------------------
eval_dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truth
})

print("\n⚙️ Running RAGAS Evaluation...\n")

# Run RAGAS metrics
evaluation_results = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, context_precision, context_recall],
    llm=ragas_llm,
    raise_exceptions=False
)

# Convert to DataFrame and keep only scores
df = evaluation_results.to_pandas()[["question", "faithfulness", "context_precision", "context_recall"]]

print("\n✅ Evaluation Results:")
print(df)

# Save to CSV
df.to_csv("rag_evaluation_results.csv", index=False)
print("\n💾 Results saved to 'rag_evaluation_results.csv'")
