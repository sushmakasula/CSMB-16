Explainable AI-Based Digital Content Authenticity and Website Trust Assessment Using Deep Learning

1. Introduction

The rapid development of Generative Artificial Intelligence (GenAI) has transformed the way digital content is created, shared, and consumed. AI-powered tools can now generate highly realistic, meaningful, and human-like text within seconds. Although these technologies provide several benefits, they also introduce challenges related to misinformation, content manipulation, and digital information reliability.

It has become increasingly difficult for users to distinguish between AI-generated and human-written content. Additionally, not every website available on the internet provides accurate, reliable, and trustworthy information.

To address these challenges, this project introduces an Explainable AI-Based Digital Content Authenticity and Website Trust Assessment System using deep learning and Natural Language Processing (NLP).

The proposed framework analyzes textual content using advanced transformer-based models such as BERT, RoBERTa, and DeBERTa. It identifies whether the given content is likely to be AI-generated or human-written.

Along with content classification, the system evaluates website credibility using multiple indicators, including HTTPS security, domain information, website metadata, and author availability.

By integrating content authenticity detection, Explainable AI techniques, and website trust assessment, the system generates an overall Digital Content Authenticity Score to help users understand the reliability of online information.

2. Problem Statement

The increasing availability of AI content generation tools has made it challenging to identify the original source and authenticity of online information.

Existing AI-generated content detection approaches mainly focus on text classification and may not provide sufficient explanations for their predictions. Similarly, website security indicators alone cannot guarantee that the information published on a website is accurate or trustworthy.

Therefore, there is a need for an integrated system that can:

Identify AI-generated and human-written content.

Explain the reasons behind the classification results.

Evaluate website credibility using relevant indicators.

Combine content analysis and website assessment into an understandable score.

This project aims to address these challenges through an Explainable AI-based framework.

3. Objectives

The major objectives of this project are:

To detect AI-generated and human-written digital content.

To analyze textual content using transformer-based deep learning models.

To compare BERT, RoBERTa, and DeBERTa for content classification.

To implement Explainable AI techniques for understanding model predictions.

To assess website credibility using security and domain-related indicators.

To generate an overall Digital Content Authenticity Score.

To develop a user-friendly interface for submitting website URLs or text.

To generate automated reports containing analysis results and explanations.

To improve transparency and user awareness regarding online information.

4. Proposed System

The proposed system combines deep learning-based text detection with website trust assessment.

Users can provide either a website URL or directly enter textual content into the application.

The system processes the input and performs the following major operations:

Input Collection: Accepts a website URL or textual content from the user.

Content Extraction: Extracts relevant textual information from the provided website when a URL is submitted.

Text Preprocessing: Cleans and prepares the extracted text for model analysis.

AI Content Detection: Uses transformer-based models to classify the content as AI-generated or human-written.

Explainable AI Analysis: Provides explanations that help users understand the model's prediction.

Website Trust Assessment: Evaluates website credibility using HTTPS security, domain information, metadata, and author availability.

Authenticity Score Generation: Combines the analysis results to produce an overall Digital Content Authenticity Score.

Report Generation: Presents the final analysis through an understandable report.

5. Technologies and Tools Used

Technology

Purpose

Python

Core programming language

Deep Learning

Content classification

NLP

Text processing and analysis

BERT

Transformer-based text classification

RoBERTa

AI-generated content detection

DeBERTa

Advanced contextual text analysis

Explainable AI (XAI)

Interpretation of model predictions

Machine Learning

Classification and evaluation

HTML, CSS, JavaScript

User interface development

Git and GitHub

Version control and project management

Note: The technologies listed represent the proposed project technology stack. Update them according to the tools actually implemented.

6. Transformer Models

The project considers three transformer-based models for identifying AI-generated content.

6.1 BERT

BERT stands for Bidirectional Encoder Representations from Transformers.

Understands the context of words from both directions.

Captures relationships between words in a sentence.

Supports text classification tasks.

Provides a foundation for contextual language understanding.

6.2 RoBERTa

RoBERTa stands for Robustly Optimized BERT Pretraining Approach.

An optimized version of the BERT architecture.

Uses an improved pretraining approach.

Learns contextual representations from large amounts of text.

Can be used to distinguish between AI-generated and human-written content.

6.3 DeBERTa

DeBERTa stands for Decoding-enhanced BERT with Disentangled Attention.

Uses disentangled attention mechanisms.

Separates content and position information.

Captures complex contextual relationships.

Provides another transformer architecture for comparative evaluation.

The models are evaluated based on their classification performance, including accuracy, precision, recall, and F1-score.

7. Explainable Artificial Intelligence (XAI)

Explainable AI is an important component of this project.

Deep learning models can produce predictions without clearly showing users how those predictions were reached. Explainable AI techniques help make model decisions more understandable.

The proposed system uses explainability methods to provide insights into the classification results.

The explanations aim to:

Highlight important words or text patterns.

Show which parts of the input influenced the prediction.

Improve transparency in AI-based classification.

Help users understand the model's output.

This makes the system more understandable and user-friendly.

8. Website Trust Assessment

Apart from detecting AI-generated content, the system evaluates the credibility of the website providing the information.

The following indicators are considered:

1. HTTPS Security

Checks whether the website uses HTTPS to establish an encrypted connection.

2. Domain Information

Examines available domain-related information to understand the website's background.

3. Website Metadata

Analyzes available metadata, such as website title, description, and other relevant information.

4. Author Availability

Checks whether author details or ownership information are available.

5. Website Credibility

Combines available indicators to provide an assessment of website trustworthiness.

Important: These indicators provide credibility signals, not proof that a website or its published information is genuine.

9. Digital Content Authenticity Score

The system combines the results of AI-generated content detection and website trust assessment to produce an overall Digital Content Authenticity Score.

The score is intended to provide users with a simple understanding of the analyzed content and its source.

The assessment considers:

Content classification results.

Model prediction confidence.

Explainability information.

Website security indicators.

Domain-related information.

Author and metadata availability.

The score should be interpreted as an assessment generated by the proposed system, rather than a guarantee that the information is factually correct.

10. System Workflow

The overall workflow of the proposed system is:

User Input (URL / Text)

↓

Content Extraction

↓

Text Preprocessing

↓

Transformer-Based Model Analysis

↓

AI-Generated / Human-Written Classification

↓

Explainable AI Analysis

↓

Website Trust Assessment

↓

Digital Content Authenticity Score

↓

Final Report Generation

11. Key Features

Dual Input Support: Accepts both website URLs and direct text input.

AI Content Detection: Identifies whether text is likely to be AI-generated or human-written.

Transformer Model Comparison: Supports evaluation of BERT, RoBERTa, and DeBERTa.

Explainable Predictions: Provides understandable insights into model decisions.

Website Trust Evaluation: Analyzes multiple website credibility indicators.

Authenticity Scoring: Generates a combined assessment score.

User-Friendly Interface: Makes the analysis process simple and accessible.

Automated Reports: Presents content detection and website assessment results in a structured format.

12. Applications

This project can be useful in several areas:

Education: Helps students and educators analyze digital content.

Digital Journalism: Supports preliminary examination of online articles.

Research: Assists researchers in studying AI-generated textual content.

Cybersecurity Awareness: Encourages users to examine website security and credibility indicators.

Social Media: Helps users become more aware of AI-generated information.

General Internet Usage: Supports informed evaluation of online information.

13. Advantages

Combines AI-generated content detection and website trust assessment.

Uses advanced transformer-based language models.

Provides explanations instead of only classification results.

Supports both URL-based and text-based analysis.

Improves awareness of digital content reliability.

Offers an integrated approach to content and website evaluation.

14. Limitations

AI-generated text detection is not always completely accurate.

Human-edited AI-generated content may be difficult to identify.

Detection performance may vary depending on the dataset and writing style.

Website credibility indicators cannot independently establish factual accuracy.

Model predictions should be treated as supporting information rather than absolute proof.

15. Future Enhancements

The project can be further improved through the following enhancements:

Support for multiple languages.

Detection of AI-generated images and multimedia content.

Integration of additional transformer-based models.

Real-time website analysis.

Improved explainability techniques.

Integration with fact-checking platforms.

Browser extension for analyzing online content.

Continuous model improvement using updated datasets.

Enhanced reporting with visual charts and detailed analysis.

16. Project Structure

Explainable-AI-Digital-Content-Authenticity/
│
├── abstract/
│   └── abstract.md
│
├── papers/
│   ├── Reference_Paper_1.pdf
│   ├── Reference_Paper_2.pdf
│   └── Reference_Paper_3.pdf
│
└── README.md

17. Conclusion

The Explainable AI-Based Digital Content Authenticity and Website Trust Assessment System proposes an integrated approach to addressing the challenges associated with AI-generated digital content and online information reliability.

By combining transformer-based deep learning models, Explainable AI techniques, and website credibility assessment, the proposed framework aims to provide users with a better understanding of digital content authenticity.

The system not only identifies whether content is likely to be AI-generated or human-written but also provides explanations and evaluates relevant website trust indicators.

Overall, this project aims to promote transparency, accountability, and informed decision-making in the rapidly evolving digital environment.

18. Repository

GitHub Repository: Explainable AI-Based Digital Content Authenticity

Developed as an academic project focused on Explainable Artificial Intelligence, Deep Learning, Natural Language Processing, and Website Trust Assessment.