"""rag_layer.py"""
import os
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

class NetworkKnowledgeBase:
    """Network troubleshooting knowledge base"""

    @staticmethod
    def get_troubleshooting_docs() -> List[Dict[str, str]]:
        """Return network troubleshooting documentation"""
        return [
            {
                "title": "High Packet Loss",
                "content": """
                High packet loss can indicate:
                1. Physical layer issues (damaged cables, bad connectors)
                2. Network congestion (too much traffic)
                3. Faulty network hardware (switches, routers)
                4. Wireless interference (for WiFi)
                5. Buffer overflow in network devices

                Troubleshooting steps:
                - Check physical connections
                - Monitor bandwidth usage
                - Check for duplicate IP addresses
                - Verify QoS settings
                - Update network device firmware
                """
            },
            {
                "title": "High Latency",
                "content": """
                High latency (ping times) can be caused by:
                1. Network congestion
                2. Long physical distance
                3. Router/switch processing delays
                4. DNS resolution issues
                5. Firewall inspection overhead

                Troubleshooting steps:
                - Use traceroute to identify where delay occurs
                - Check bandwidth utilization
                - Verify routing tables
                - Test with direct IP (bypass DNS)
                - Check for rate limiting
                """
            },
            {
                "title": "Network Congestion",
                "content": """
                Network congestion occurs when:
                1. Traffic exceeds available bandwidth
                2. Too many simultaneous connections
                3. Large file transfers
                4. Broadcast storms
                5. DDoS attacks

                Solutions:
                - Implement QoS (Quality of Service)
                - Increase bandwidth
                - Use traffic shaping
                - Implement connection limits
                - Deploy load balancing
                - Enable flow control
                """
            },
            {
                "title": "Connection Drops",
                "content": """
                Frequent connection drops may indicate:
                1. Unstable network hardware
                2. Power issues
                3. Overheating equipment
                4. Firmware bugs
                5. ISP issues

                Troubleshooting:
                - Check error counters on interfaces
                - Monitor temperature of devices
                - Check power supply stability
                - Update firmware
                - Contact ISP if issue persists
                """
            },
            {
                "title": "Bandwidth Saturation",
                "content": """
                Bandwidth saturation symptoms:
                1. Slow download/upload speeds
                2. Video buffering
                3. VoIP quality issues
                4. Increased latency

                Solutions:
                - Identify bandwidth-heavy applications
                - Implement traffic prioritization
                - Schedule large transfers during off-peak
                - Upgrade connection speed
                - Use compression where possible
                """
            },
            {
                "title": "DNS Issues",
                "content": """
                DNS problems can cause:
                1. Slow website loading
                2. Name resolution failures
                3. Intermittent connectivity

                Troubleshooting:
                - Test with alternative DNS servers (8.8.8.8, 1.1.1.1)
                - Clear DNS cache
                - Check DNS server response times
                - Verify DNS configuration
                - Use nslookup/dig for diagnostics
                """
            }
        ]

    @staticmethod
    def as_documents() -> List[Document]:
        """Convert troubleshooting docs into LangChain Documents"""
        docs = []
        for item in NetworkKnowledgeBase.get_troubleshooting_docs():
            docs.append(
                Document(
                    page_content=item["content"],
                    metadata={"title": item["title"]},
                )
            )
        return docs


class NetworkRAG:
    """RAG system for network troubleshooting"""

    INDEX_PATH = "network_rag"

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large"
        )

    def save_local(self) -> None:
        """Save local vector store"""
        if os.path.exists(self.INDEX_PATH):
            print("Local vector store already exists. Skipping save_local().")
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )

        documents = splitter.split_documents(
            NetworkKnowledgeBase.as_documents()
        )

        vectorstore = FAISS.from_documents(
            documents, self.embeddings
        )
        vectorstore.save_local(self.INDEX_PATH)

    def retrieve_network_knowledge(self, query: str, k: int = 3):
        """Retrieve network knowledge"""
        if not os.path.exists(self.INDEX_PATH):
            print("Local vector store not found. Call save_local() first.")
            self.save_local()

        vectorstore = FAISS.load_local(
            self.INDEX_PATH,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        return vectorstore.similarity_search(query, k=k)


if __name__ == "__main__":
    result = NetworkRAG().retrieve_network_knowledge("network slow and take longer time")
    print(result)
