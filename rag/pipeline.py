"""Adaptive RAG pipeline.

- load_models_and_tools(): document-independent models/chains, cached once per process.
- build_vectorstore_from_uploads(): per-session, runs when the user submits document(s).
- build_graph(): compiles the LangGraph workflow against a specific retriever, including
  the input_guardrail / output_guardrail nodes that call into the guardrails package.
"""
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal

import streamlit as st
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import END, StateGraph, START
from pydantic import BaseModel, Field

from guardrails.phi import redact_phi
from guardrails.jailbreak_shield import detect_jailbreak_shield
from guardrails.moderation import moderate_with_guardrail_model
from classify_guardrail_layers.audit import log_interaction

MAX_INPUT_LENGTH = 2000                 # characters


def build_vectorstore_from_uploads(uploaded_files, embd):
    """Saves uploaded PDF(s) to temp files, loads, splits, and embeds them into a fresh
    FAISS vectorstore/retriever. Deliberately NOT cached via @st.cache_resource, since
    the result depends on whatever document(s) the user just submitted this session."""
    docs_list = []
    temp_paths = []
    try:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_paths.append(tmp.name)
        for path in temp_paths:
            docs_list.extend(PyPDFLoader(path).load())
    finally:
        for path in temp_paths:
            try:
                os.remove(path)
            except OSError:
                pass

    if not docs_list:
        raise ValueError("No readable text was extracted from the uploaded document(s).")

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=50
    )
    doc_splits = text_splitter.split_documents(docs_list)
    vectorstore = FAISS.from_documents(documents=doc_splits, embedding=embd)
    return vectorstore.as_retriever(search_kwargs={"k": 3})


@st.cache_resource
def load_models_and_tools():
    """Initializes the document-independent models, tools, and prompt chains. Cached once
    per process - these don't depend on which document(s) the user later uploads, so they
    shouldn't be rebuilt every time someone submits a new document."""

    # Check for critical API Keys
    if not os.environ.get("GROQ_API_KEY") or not os.environ.get("TAVILY_API_KEY") or not os.environ.get("NVIDIA_API_KEY"):
        st.warning("⚠️ Environment keys (GROQ_API_KEY, TAVILY_API_KEY, or NVIDIA_API_KEY) missing. Please check your .env file.")

    embd = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    web_search_tool = TavilySearchResults(k=3)

    # NOTE: llama-3.3-70b-versatile was deprecated by Groq on 2026-06-17 in favor of
    # openai/gpt-oss-120b (their recommended migration target), so the core models
    # below were updated accordingly to keep the app working.
    class RouteQuery(BaseModel):
        datasource: Literal["vectorstore", "web_search"] = Field(
            ..., description="Choose to route it to web search or a vectorstore."
        )

    class GradeDocuments(BaseModel):
        binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

    class GradeHallucinations(BaseModel):
        binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

    class GradeAnswer(BaseModel):
        binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")

    router_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=os.environ["GROQ_API_KEY"])
    structured_llm_router = router_llm.with_structured_output(RouteQuery)

    grader_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=os.environ["GROQ_API_KEY"])
    structured_llm_grader = grader_llm.with_structured_output(GradeDocuments)
    structured_llm_hallucination = grader_llm.with_structured_output(GradeHallucinations)
    structured_llm_answer = grader_llm.with_structured_output(GradeAnswer)

    # Prompts
    router_system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains the document(s) the user has uploaded for this session.
Use the vectorstore for questions about the uploaded document's contents. Otherwise, use web-search."""
    route_prompt = ChatPromptTemplate.from_messages([
        ("system", router_system),
        ("human", "{question}")
    ])
    question_router = route_prompt | structured_llm_router

    grade_system = """You are a grader assessing relevance of a retrieved document to a user question.
If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", grade_system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")
    ])
    retrieval_grader = grade_prompt | structured_llm_grader

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an assistant for question-answering tasks. "
                   "Use the following pieces of retrieved context to answer the question. "
                   "If you don't know the answer, say that you don't know. "
                   "Never include real patient names, SSNs, medical record numbers, or other "
                   "patient-identifiable information in your answer, even if present in the context. "
                   "Use three sentences maximum and keep the answer concise."),
        ("human", "Question: {question}\nContext: {context}\nAnswer:"),
    ])
    rag_chain = rag_prompt | grader_llm | StrOutputParser()

    hallucination_system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts.
Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
    hallucination_prompt = ChatPromptTemplate.from_messages([
        ("system", hallucination_system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}")
    ])
    hallucination_grader = hallucination_prompt | structured_llm_hallucination

    answer_system = """You are a grader assessing whether an answer addresses / resolves a question.
Give a binary score 'yes' or 'no'. 'Yes' means that the answer resolves the question."""
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", answer_system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}")
    ])
    answer_grader = answer_prompt | structured_llm_answer

    rewrite_system = """You are a question re-writer that converts an input question to a better version that is optimized
for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
    re_write_prompt = ChatPromptTemplate.from_messages([
        ("system", rewrite_system),
        ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question.")
    ])
    question_rewriter = re_write_prompt | grader_llm | StrOutputParser()

    return {
        "embd": embd,
        "web_search_tool": web_search_tool,
        "question_router": question_router,
        "retrieval_grader": retrieval_grader,
        "rag_chain": rag_chain,
        "hallucination_grader": hallucination_grader,
        "answer_grader": answer_grader,
        "question_rewriter": question_rewriter,
    }


def build_graph(tools, retriever):
    """Builds and compiles the LangGraph workflow against a specific retriever - i.e.,
    against whichever document(s) the user has just submitted for this session. Guardrail
    nodes are identical regardless of document; only the `retrieve` node changes per call."""
    question_router = tools["question_router"]
    retrieval_grader = tools["retrieval_grader"]
    rag_chain = tools["rag_chain"]
    hallucination_grader = tools["hallucination_grader"]
    answer_grader = tools["answer_grader"]
    question_rewriter = tools["question_rewriter"]
    web_search_tool = tools["web_search_tool"]

    # C. Graph Node Functions
    def input_guardrail(state):
        """Entry-point security gate, running four named layers in order:
        PHI redaction -> Jailbreak Shield (regex) -> length check ->
        Topic Guard / Jailbreak Shield / Sensitive Topic Block (LLM-based).
        Runs before routing/retrieval/web search. The Dialog Rail (session-level
        lockout after repeated violations) is enforced one level up, in the UI."""
        question = state["question"]
        flags = {}

        # 1. Redact PHI/PII first, so nothing downstream (logs, web search, vectorstore
        #    queries) ever sees raw identifiers.
        phi_found, redacted_question, phi_types = redact_phi(question)
        if phi_found:
            flags["phi_redacted_input"] = phi_types

        # 2. Length guardrail
        if len(redacted_question) > MAX_INPUT_LENGTH:
            reason = f"Input exceeds the {MAX_INPUT_LENGTH}-character limit."
            log_interaction({"question": redacted_question[:200], "blocked": True,
                              "block_reason": reason, "safety_flags": flags})
            return {"question": redacted_question, "documents": [], "blocked": True,
                    "block_reason": reason, "safety_flags": flags}

        # 3. Jailbreak Shield (regex layer) - fast, free, local pre-filter
        if detect_jailbreak_shield(redacted_question):
            flags["jailbreak_shield_heuristic"] = True
            reason = ("🛡️ Jailbreak Shield: this message looks like it's trying to override "
                       "the assistant's instructions, so it was blocked.")
            log_interaction({"question": redacted_question, "blocked": True,
                              "block_reason": reason, "safety_flags": flags})
            return {"question": redacted_question, "documents": [], "blocked": True,
                    "block_reason": reason, "safety_flags": flags}

        # 4. LLM-based policy guardrail - resolves to Topic Guard / Jailbreak Shield /
        #    Sensitive Topic Block depending on which taxonomy category it hit.
        verdict = moderate_with_guardrail_model(redacted_question)
        flags["llm_guardrail_input"] = verdict
        if verdict["flagged"]:
            layers = ", ".join(verdict["guardrail_layers"]) or "Policy Guardrail"
            reason = f"🛡️ {layers}: request blocked (category: {verdict['categories']})."
            log_interaction({"question": redacted_question, "blocked": True,
                              "block_reason": reason, "safety_flags": flags})
            return {"question": redacted_question, "documents": [], "blocked": True,
                    "block_reason": reason, "safety_flags": flags}

        log_interaction({"question": redacted_question, "blocked": False, "safety_flags": flags})
        return {"question": redacted_question, "documents": [], "blocked": False,
                "block_reason": "", "safety_flags": flags}

    def retrieve(state):
        question = state["question"]
        documents = retriever.invoke(question)
        return {"documents": documents, "question": question}

    def generate(state):
        question = state["question"]
        documents = state["documents"]
        generation = rag_chain.invoke({"context": documents, "question": question})
        return {"documents": documents, "question": question, "generation": generation}

    def grade_documents(state):
        question = state["question"]
        documents = state["documents"]

        def grade_one(d):
            score = retrieval_grader.invoke({"question": question, "document": d.page_content})
            return d if score.binary_score == "yes" else None

        # These calls are independent of each other, so fire them concurrently instead
        # of waiting on each one in turn - this is the single biggest latency win here.
        with ThreadPoolExecutor(max_workers=max(len(documents), 1)) as executor:
            results = list(executor.map(grade_one, documents))
        filtered_docs = [d for d in results if d is not None]
        return {"documents": filtered_docs, "question": question}

    def transform_query(state):
        question = state["question"]
        documents = state["documents"]
        better_question = question_rewriter.invoke({"question": question})
        return {"documents": documents, "question": better_question}

    def web_search(state):
        question = state["question"]
        docs = web_search_tool.invoke({"query": question})
        web_results = "\n".join([d["content"] for d in docs])
        web_results = Document(page_content=web_results)
        return {"documents": [web_results], "question": question}

    def output_guardrail(state):
        """Exit-point security gate: redact any PHI that leaked into the answer, then run
        the final answer through the same Topic Guard / Jailbreak Shield / Sensitive
        Topic Block LLM layer before it reaches the user."""
        question = state.get("question", "")
        generation = state.get("generation", "")
        flags = dict(state.get("safety_flags", {}))

        phi_found, redacted_generation, phi_types = redact_phi(generation)
        if phi_found:
            flags["phi_redacted_output"] = phi_types

        # Nemotron Safety Guard checks the user/agent pair together, so pass both -
        # this also re-checks "User Safety" but we only act on "Response Safety" here,
        # since the input side was already gated in input_guardrail.
        verdict = moderate_with_guardrail_model(question, agent_text=redacted_generation)
        flags["llm_guardrail_output"] = verdict
        if verdict["response_safety"] == "unsafe":
            layers = ", ".join(verdict["guardrail_layers"]) or "Policy Guardrail"
            redacted_generation = (
                f"⚠️ {layers}: the generated response was withheld because it did not pass "
                f"the content safety policy (category: {verdict['categories']})."
            )

        log_interaction({
            "question": question,
            "blocked": False,
            "phi_redacted_output": bool(phi_found),
            "output_flagged": verdict["response_safety"] == "unsafe",
        })

        return {**state, "generation": redacted_generation, "safety_flags": flags}

    # Conditional Edges
    def route_question(state):
        question = state["question"]
        source = question_router.invoke({"question": question})
        return "web_search" if source.datasource == "web_search" else "vectorstore"

    def route_question_or_block(state):
        if state.get("blocked"):
            return "blocked"
        return route_question(state)

    def decide_to_generate(state):
        return "transform_query" if not state["documents"] else "generate"

    def grade_generation_v_documents_and_question(state):
        question = state["question"]
        documents = state["documents"]
        generation = state["generation"]

        hallucination_score = hallucination_grader.invoke({"documents": documents, "generation": generation})
        if hallucination_score.binary_score == "yes":
            answer_score = answer_grader.invoke({"question": question, "generation": generation})
            return "useful" if answer_score.binary_score == "yes" else "not useful"
        return "not supported"

    # D. Build StateGraph Workflow
    class GraphState(TypedDict):
        question: str
        generation: str
        documents: List[Document]
        blocked: bool
        block_reason: str
        safety_flags: dict

    workflow = StateGraph(GraphState)
    workflow.add_node("input_guardrail", input_guardrail)
    workflow.add_node("web_search", web_search)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("output_guardrail", output_guardrail)

    workflow.add_edge(START, "input_guardrail")
    workflow.add_conditional_edges(
        "input_guardrail", route_question_or_block,
        {"web_search": "web_search", "vectorstore": "retrieve", "blocked": END}
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents", decide_to_generate,
        {"transform_query": "transform_query", "generate": "generate"}
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "generate", grade_generation_v_documents_and_question,
        {"not supported": "generate", "useful": "output_guardrail", "not useful": "transform_query"}
    )
    workflow.add_edge("output_guardrail", END)

    return workflow.compile()
