# AI and Data Engineering Labs

This repository brings together my lab work in machine learning, document processing, and AI application development. The two main projects are a fraud-detection dashboard and a document-based Q&A assistant.

## Where to start

| Project | Main tools | Folder |
| --- | --- | --- |
| Fraud Detection and Explainability Dashboard | XGBoost, SHAP, Streamlit | [Lab 02](./lab-02-data-engineering-ingestion/) |
| Policy Q&A Assistant | LangChain, OpenAI, FAISS | [Lab 04](./lab-04-domain-rag-qa-agent/) |
| Data ingestion scaffold | Initial project structure | [Lab 03 — in progress](./lab-03-data-engineering-ingestion/) |

## Fraud Detection and Explainability Dashboard

This project follows the workflow from preparing transaction data to reviewing model predictions in an application.

- Created stratified training, validation, and test splits, excluding the identifier column from model inputs.
- Trained an XGBoost classifier and selected a decision threshold on the validation set using a recall target.
- Saved evaluation metrics and precision-recall/ROC plots.
- Added SHAP explanations to show which features influence individual predictions and the model overall.
- Built a Streamlit dashboard with an overview, transaction inspector, and model-health page.

The dataset is preprocessed and balanced, which is an important limitation when interpreting the results. To run the dashboard, obtain the dataset and run the training script to generate the model artifacts first.

[Setup, dataset details, and project documentation](./lab-02-data-engineering-ingestion/README.md)

## Policy Q&A Assistant

This project explores retrieval-augmented generation using a small sample corpus of university policy documents.

- Loads and cleans documents, splits text into chunks, and preserves source metadata.
- Creates OpenAI embeddings and stores them in a local FAISS index.
- Uses a history-aware retriever to handle follow-up questions.
- Generates answers from retrieved passages and displays source references.
- Includes example conversations, evaluation questions, and a script for checking source retrieval and response latency.

The project uses configuration and environment variables for model settings, retrieval options, and API credentials. Publishing saved evaluation results is a remaining task.

[Setup, architecture, and project documentation](./lab-04-domain-rag-qa-agent/README.md)

## Running the projects

Each project has its own dependencies and setup instructions. Open its folder and follow the project README for the required data, environment variables, training, or indexing steps.

Lab 03 is an early ingestion scaffold. Start with Labs 02 and 04 to review the main implementations.

## Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Streamlit, LangChain, OpenAI APIs, and FAISS.
