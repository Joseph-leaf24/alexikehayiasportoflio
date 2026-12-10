/**
 * Portfolio content: every specialization's projects. `image` is the card cover and
 * `images` the project-page gallery; all are real screenshots from the projects.
 */
import sdgImg from "@/assets/SDG-Indicators.webp";
import ikeaImg from "@/assets/Ikea-Card-Skimming.webp";
import cv1_accuracyCurves from "@/assets/Accuracy-Curves-Occupied-Unoccupied-Classrooms.webp";
import cv1_lossCurves from "@/assets/Loss-Curves-Occupied-Unoccupied-Classrooms.webp";
import cv1_modelAccuracy from "@/assets/Model-Accuracy-Occupied-Unoccupied-Classrooms.webp";
import cv1_modelXAI from "@/assets/XAI-Empty-Classroom.webp";

import computerVisionImg_root from "@/assets/CV-Roots-Output-2.webp";
import computerVisionImg_root_1 from "@/assets/CV-Roots-Output-1.webp";
import computerVisionImg_root_2 from "@/assets/CV-Roots-Output-3.webp";
import computerVisionImg_root_3 from "@/assets/Robotics-Inoculation.webp";

import machineLearningImg_1 from "@/assets/ML-ANWB-Application.webp";
import machineLearningImg_2 from "@/assets/ML-ANWB-Model-Conf-Matrix.webp";
import machineLearningImg_3 from "@/assets/ML-ANWB-Model-Learning-Curves.webp";

import nlpImg_1 from "@/assets/NLP-Main-Page.webp";
import nlpImg_2 from "@/assets/NLP-Results-Page.webp";

import coreImg_dashboard from "@/assets/CORE-Dashboard.webp";
import coreImg_langgraph from "@/assets/CORE-LangGraph-Flowchart.webp";
import coreImg_performance from "@/assets/CORE-Performance-Iterations.webp";
import coreImg_langsmith from "@/assets/CORE-LangSmith-Costs.webp";

import researchImg_1 from "@/assets/Chatbots-Scientific-Research.webp";

import mlops_thumbnail from "@/assets/MLOps-Thumbnail.webp";
import mlopsImg_1 from "@/assets/Azure-Architecture-Diagram.webp";
import mlopsImg_2 from "@/assets/CLI-Training.webp";
import mlopsImg_3 from "@/assets/MLOps-Learning-Curves.webp";
import mlopsImg_4 from "@/assets/Airflow.webp";

import { ProjectData } from "@/types/project";

export const projectData: ProjectData = {
  dataAnalytics: {
    title: "Data Analytics",
    description:
      "Interactive dashboards and business intelligence solutions using Microsoft Power BI for public health and security analytics.",
    projects: [
      {
        title: "Tuberculosis Analysis in Zimbabwe",
        description: "A Power BI dashboard on tuberculosis trends in Zimbabwe, made to support health decision-making.",
        image: sdgImg,
        tags: ["Power BI", "Public Health", "SDG Tracking"],
        highlights: [
          "Benchmarks Zimbabwe against neighbouring countries by region",
          "Tracks progress toward the SDG 3 health goals",
          "Built on WHO data, prepared in Excel",
        ],
        concepts: ["Exploratory Data Analysis", "Data Visualisation", "Time Series Analysis", "Regional Benchmarking"],
        tools: ["Microsoft Power BI", "Excel", "WHO Data APIs"],

        powerBiUrl:
          "https://app.powerbi.com/view?r=eyJrIjoiZTQyMzU2ZTEtNzJjZi00MzRmLWE0M2UtYjBlYmIzM2MxYzExIiwidCI6IjBhMzM1ODliLTAwMzYtNGZlOC1hODI5LTNlZDA5MjZhZjg4NiIsImMiOjl9",
      },
      {
        title: "IKEA Card Skimming Detection Dashboard",
        description:
          "A Power BI dashboard that tracks payment-terminal movements at IKEA Breda, helping the security team spot unusual redeployment patterns and card-skimming risks.",
        context: "For the IKEA Breda security team",
        image: ikeaImg,
        tags: ["Power BI", "Security Analytics", "Retail"],
        highlights: [
          "Analyses employee behaviour around the terminals",
          "Pinpoints security risk hotspots in the store",
          "Data from SQL Server, modelled in Power BI",
        ],
        concepts: [
          "Security Risk Analytics",
          "Operational Intelligence",
          "Employee Behaviour Analysis",
          "Compliance Monitoring",
        ],
        tools: ["Microsoft Power BI", "SQL Server", "Excel"],
        powerBiUrl:
          "https://app.powerbi.com/view?r=eyJrIjoiMTMxMDM2MGItYzI3ZC00MzI3LTk2YjktMzg0ODE2YzhkM2E5IiwidCI6IjBhMzM1ODliLTAwMzYtNGZlOC1hODI5LTNlZDA5MjZhZjg4NiIsImMiOjl9",
      },
    ],
  },

  computerVision: {
    title: "Computer Vision",
    description:
      "Advanced image processing and AI solutions for applications such as occupancy detection and agricultural phenotyping.",
    projects: [
      {
        title: "Classroom Occupancy Detection with Explainable AI",
        description:
          "A CNN classifier that tells whether a classroom is occupied, with Grad-CAM heat maps that explain each prediction.",
        image: cv1_modelXAI,
        images: [cv1_accuracyCurves, cv1_lossCurves, cv1_modelAccuracy, cv1_modelXAI],
        captions: [
          "Accuracy curves for occupied and unoccupied classrooms",
          "Loss curves for occupied and unoccupied classrooms",
          "Model accuracy per class",
          "Grad-CAM heat map on an empty classroom",
        ],
        tags: ["CNN", "Explainable AI", "Real-time Processing"],
        highlights: [
          "Designed privacy-first, for university space optimisation",
          "Built in TensorFlow/Keras, with OpenCV for image preparation",
          "Accuracy and loss tracked for the occupied and unoccupied classes",
        ],
        concepts: [
          "Convolutional Neural Networks",
          "Grad-CAM Explainability",
          "Image Classification",
          "Responsible AI",
        ],
        tools: ["Python", "TensorFlow/Keras", "OpenCV", "Matplotlib"],
      },
      {
        title: "Primary Root Detection Pipeline (NPEC)",
        description:
          "A computer vision pipeline that segments plant roots in petri-dish images and measures their length automatically, removing the need for manual measurement.",
        context: "For NPEC, the Netherlands Plant Eco-phenotyping Centre",
        image: computerVisionImg_root,
        images: [computerVisionImg_root_1, computerVisionImg_root_2, computerVisionImg_root_3],
        captions: [
          "Detected plants and root zones",
          "Root mask and skeletonised roots",
          "Robotic inoculation in the simulation",
        ],
        tags: ["Image Segmentation", "Agricultural AI", "Robotics Integration"],
        highlights: [
          "Reinforcement learning guides a robotic arm to inoculate seeds where the segmentation points",
          "The robot runs in a virtual OT2 environment",
          "Roots are skeletonised to measure each one",
        ],
        concepts: ["Image Segmentation", "Skeletonisation", "Feature Extraction", "Transfer Learning"],
        tools: ["Python", "TensorFlow/Keras", "OpenCV", "Stable-Baselines3"],
      },
    ],
  },

  machineLearning: {
    title: "Machine Learning",
    description:
      "End-to-end ML solutions following CRISP-DM methodology for real-world prediction and classification tasks.",
    projects: [
      {
        title: "Accident Detection & Risk Analysis",
        description:
          "A deep learning classifier that predicts accident risk levels, built end to end with the CRISP-DM methodology.",
        image: machineLearningImg_1,
        images: [machineLearningImg_1, machineLearningImg_2, machineLearningImg_3],
        captions: ["The Streamlit app", "Confusion matrix", "Learning curves"],
        tags: ["Deep Learning", "CRISP-DM", "Risk Prediction"],
        highlights: [
          "SQL-based data pipeline feeding the classifier",
          "Interactive Streamlit app for exploring predictions",
          "Confusion matrix and learning curves to check the model",
        ],
        concepts: ["CRISP-DM Lifecycle", "Deep Learning Classification", "Feature Engineering", "Real-time Prediction"],
        tools: ["Python", "TensorFlow/Keras", "SQL", "Streamlit"],
      },
    ],
  },

  nlp: {
    title: "Natural Language Processing",
    description:
      "Advanced text processing and multilingual (English and Greek) AI for emotion detection and content analysis.",
    projects: [
      {
        title: "Greek Emotion Detection with Translation",
        description: "An NLP pipeline that detects emotion in Greek and English YouTube videos.",
        image: nlpImg_1,
        images: [nlpImg_1, nlpImg_2],
        captions: ["Main page", "Results page"],
        tags: ["Multilingual NLP", "Speech Recognition", "Emotion AI"],
        highlights: [
          "Whisper turns speech into text, then Greek is translated to English",
          "A transformer model classifies the emotion of each line",
          "Scores emotion intensity, not just the emotion label",
        ],
        concepts: ["Speech-to-Text", "Machine Translation", "Emotion Classification", "Pipeline Engineering"],
        tools: ["Python", "HuggingFace Transformers", "Whisper", "OpenAI API"],
      },
      {
        title: "CORE: Coordinated Order Recognition & Enrichment",
        description:
          "An agentic AI pipeline for Move Intermodal, where half of all transport orders arrive by email. Built with LangGraph, it reads the inbox, sorts emails into orders and non-orders, extracts the order data and enriches it with customer history, then converts each order to XML for the company's Transport Management System. A React and FastAPI dashboard over Snowflake lets the customer care team review and edit orders, so people stay in control.",
        context: "For Move Intermodal",
        image: coreImg_dashboard,
        images: [coreImg_dashboard, coreImg_langgraph, coreImg_performance, coreImg_langsmith],
        captions: [
          "The order dashboard",
          "The LangGraph pipeline",
          "Accuracy over the four iterations",
          "LangSmith cost tracking",
        ],
        tags: ["Agentic AI", "LangGraph", "RAG", "Email Processing"],
        highlights: [
          "Accuracy rose from 74% in iteration 1 to 98% by iteration 4",
          "276 emails processed, 74 conversations classified and 148 attachments handled",
          "About 1 minute average processing time per order",
          "LangSmith tracks the cost of every trace and of the whole system",
        ],
        concepts: [
          "Agentic Pipelines",
          "Retrieval-Augmented Generation",
          "Entity Extraction",
          "Fuzzy Matching",
          "Customer Data Enrichment",
          "LLM Observability",
        ],
        tools: ["Python", "LangGraph", "LangSmith", "LangChain", "Snowflake", "FastAPI", "React"],
      },
    ],
  },

  research: {
    title: "Scientific Research",
    description:
      "Comprehensive mixed-methods study exploring chatbot effectiveness in Small and Medium Enterprises. Combined statistical analysis with thematic research to provide actionable business recommendations.",

    projects: [
      {
        title: "Impact of Chatbots on SMEs",
        description:
          "A mixed-methods study of how chatbots affect customer satisfaction and trust in small and medium-sized enterprises (SMEs). It looked at personalisation, response speed, accuracy and functionality, compared chatbots with human support, and ended in practical recommendations for SMEs.",
        image: researchImg_1,
        images: [researchImg_1],
        captions: ["Research summary"],
        tags: ["Mixed Methods", "Business Research", "Statistical Analysis"],
        highlights: [
          "Quantitative surveys (Qualtrics, SPSS) plus qualitative interviews",
          "Thematic analysis of the interviews alongside statistical testing",
          "Recommendations on balancing efficiency with personal service, and on escalation to human agents",
        ],
        concepts: ["Mixed-Methods Research", "Statistical Testing", "Thematic Analysis", "Stakeholder Mapping"],
        tools: ["Python", "SPSS", "Qualtrics", "Excel"],
      },
    ],
  },

  mlops: {
    title: "MLOps & Deployment",
    description:
      "This section contains Machine Learning systems with containerisation, cloud deployment, and automated workflow orchestration.",
    projects: [
      {
        title: "ROALT: Root Analysis Toolkit Deployment",
        description:
          "An MLOps pipeline on Microsoft Azure that deploys, monitors and retrains the NPEC root segmentation model, so it stays accurate as new data arrives.",
        context: "Built on the NPEC root segmentation project",
        image: mlops_thumbnail,
        images: [mlopsImg_1, mlopsImg_2, mlopsImg_3, mlopsImg_4],
        captions: ["Azure architecture", "Training from the command line", "Learning curves", "Airflow pipelines"],
        tags: ["Docker", "Azure ML", "CI/CD"],
        highlights: [
          "Model versioning, drift detection and accuracy tracking catch regressions early",
          "Docker, Azure ML and Apache Airflow run the pipelines, with CI/CD through GitHub Actions",
          "FastAPI backend with a Gradio interface",
        ],
        concepts: ["MLOps Lifecycle", "Container Orchestration", "Cloud Deployment", "Workflow Automation"],
        tools: ["Docker", "Azure ML Studio", "Apache Airflow", "FastAPI", "GitHub Actions"],
      },
    ],
  },
};
