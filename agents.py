""" agents.py """
import os
import asyncio
import json
from openai import OpenAI
from mcp_client import mcp_client
from rag_layer import NetworkRAG

class TroubleshootingOrchestrator:
    """Orchestrates the troubleshooting process"""
    def __init__(self, api_key: str | None = None):
        """
        Initialize OpenAI client.
        If api_key is None, OPENAI_API_KEY from environment is used.
        """
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY")
        )


    def telemetry_agent(self, interface: str, host: str):
        """"Agent for fetching telemetry data"""
        return asyncio.run(mcp_client({"interface": interface, "host": host}))


    def rag_agent(self, symptom: str):
        """"Agent for RAG"""
        docs = NetworkRAG().retrieve_network_knowledge(symptom)
        context = "\n".join([d.page_content for d in docs])

        return self.client.responses.create(
            model="gpt-5.2",
            input=f"""
            Based on past incidents and docs:
            {context}
    
            What network issues match this symptom:
            {symptom}
            """
        )


    def diagnosis_agent(self, telemetry, rag_findings):
        """"Agent for analyzing diagnostic results"""
        return self.client.responses.create(
            model="gpt-5.2",
            reasoning={"effort": "high"},
            input=f"""
            Telemetry data:
            {telemetry}
    
            Historical knowledge:
            {rag_findings}
    
            Determine the most likely root cause of network congestion.
            Rank top 3 causes with confidence levels.
            """
        )


    def recommendation_agent(self, root_cause: str):
        """"Agent for recommendations"""
        return self.client.responses.create(
            model="gpt-5.2",
            input=f"""
            Root cause identified:
            {root_cause}
    
            Provide:
            - Immediate mitigation
            - Long-term fix
            - Monitoring improvements
            """
        )


    def run(self, interface: str, host: str, symptom: str):
        """"Run all agents"""
        telemetry_output = self.telemetry_agent(interface, host)
        rag = self.rag_agent(symptom)
        diagnosis = self.diagnosis_agent(telemetry_output, rag.output_text)
        fix = self.recommendation_agent(diagnosis.output_text)

        return {
            "telemetry": telemetry_output,
            "historical_context": rag.output_text,
            "diagnosis": diagnosis.output_text,
            "recommendations": fix.output_text
        }


if __name__ == "__main__":
    result = TroubleshootingOrchestrator().run(
        "en0", "www.google.com", "network is slow, and take longer time to download")
    print(f"Final report: {json.dumps(result, indent=4)}")
