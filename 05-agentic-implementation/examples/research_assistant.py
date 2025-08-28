"""
Research Assistant - Advanced Agentic RAG Example
Demonstrates how to build a sophisticated research assistant using agentic RAG
"""

import sys
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from agentic_rag import create_agentic_rag


class ResearchAssistant:
    """
    Advanced research assistant using agentic RAG
    """
    
    def __init__(self, enable_web_search: bool = False):
        """Initialize the research assistant"""
        print("🔬 Initializing Research Assistant...")
        
        # Create agentic RAG with plan-execute agent for structured research
        self.rag = create_agentic_rag(
            agent_type="plan_execute",
            enable_web_search=enable_web_search,
            max_iterations=8
        )
        
        # Research templates
        self.research_templates = {
            "market_analysis": [
                "What is the current market size for {topic}?",
                "Who are the major competitors in {topic}?",
                "What are the growth trends for {topic}?",
                "What are the key challenges in {topic}?"
            ],
            "technology_review": [
                "What is {topic} and how does it work?",
                "What are the advantages of {topic}?",
                "What are the limitations of {topic}?",
                "What are the latest developments in {topic}?"
            ],
            "comparative_analysis": [
                "Compare {topic} with alternatives",
                "What are the pros and cons of {topic}?",
                "When should you use {topic}?",
                "What are the cost implications of {topic}?"
            ]
        }
        
        print("✅ Research Assistant ready!")
    
    def conduct_research(self, topic: str, research_type: str = "general") -> Dict[str, Any]:
        """
        Conduct comprehensive research on a topic
        
        Args:
            topic: Research topic
            research_type: Type of research (market_analysis, technology_review, comparative_analysis, general)
        """
        print(f"🔍 Starting research on: {topic}")
        print(f"📋 Research type: {research_type}")
        
        if research_type in self.research_templates:
            # Use structured research approach
            return self._structured_research(topic, research_type)
        else:
            # Use general research approach
            return self._general_research(topic)
    
    def _structured_research(self, topic: str, research_type: str) -> Dict[str, Any]:
        """Conduct structured research using templates"""
        template_questions = self.research_templates[research_type]
        research_results = {
            "topic": topic,
            "research_type": research_type,
            "findings": {},
            "summary": "",
            "methodology": "Structured template-based research"
        }
        
        print(f"\n📊 Conducting {research_type} for {topic}...")
        print(f"Will investigate {len(template_questions)} key areas:")
        
        for i, question_template in enumerate(template_questions, 1):
            question = question_template.format(topic=topic)
            print(f"\n{i}. {question}")
            
            try:
                result = self.rag.query(question)
                research_results["findings"][f"area_{i}"] = {
                    "question": question,
                    "answer": result["answer"],
                    "confidence": result.get("confidence", 0),
                    "success": result.get("success", False),
                    "steps": result.get("iterations", 0)
                }
                
                print(f"   ✅ Completed ({result.get('iterations', 0)} steps)")
                
            except Exception as e:
                print(f"   ❌ Failed: {e}")
                research_results["findings"][f"area_{i}"] = {
                    "question": question,
                    "answer": f"Research failed: {e}",
                    "confidence": 0,
                    "success": False,
                    "error": str(e)
                }
        
        # Generate summary
        research_results["summary"] = self._generate_research_summary(research_results)
        
        return research_results
    
    def _general_research(self, topic: str) -> Dict[str, Any]:
        """Conduct general research on a topic"""
        research_query = f"Provide a comprehensive overview of {topic}, including key concepts, applications, benefits, challenges, and current trends."
        
        print(f"\n🔍 Conducting general research on: {topic}")
        
        try:
            result = self.rag.query(research_query)
            
            return {
                "topic": topic,
                "research_type": "general",
                "findings": {
                    "overview": {
                        "question": research_query,
                        "answer": result["answer"],
                        "confidence": result.get("confidence", 0),
                        "success": result.get("success", False),
                        "steps": result.get("iterations", 0)
                    }
                },
                "summary": result["answer"][:500] + "..." if len(result["answer"]) > 500 else result["answer"],
                "methodology": "General comprehensive research"
            }
            
        except Exception as e:
            return {
                "topic": topic,
                "research_type": "general",
                "findings": {"overview": {"error": str(e)}},
                "summary": f"Research failed: {e}",
                "methodology": "General comprehensive research"
            }
    
    def _generate_research_summary(self, research_results: Dict[str, Any]) -> str:
        """Generate a summary of research findings"""
        successful_findings = [
            finding for finding in research_results["findings"].values()
            if finding.get("success", False)
        ]
        
        if not successful_findings:
            return "Research could not be completed due to technical issues."
        
        summary_parts = [
            f"Research Summary for {research_results['topic']}:",
            f"Successfully investigated {len(successful_findings)} out of {len(research_results['findings'])} areas.",
            ""
        ]
        
        for i, (area_key, finding) in enumerate(research_results["findings"].items(), 1):
            if finding.get("success", False):
                answer_preview = finding["answer"][:200] + "..." if len(finding["answer"]) > 200 else finding["answer"]
                summary_parts.append(f"{i}. {finding['question']}")
                summary_parts.append(f"   {answer_preview}")
                summary_parts.append("")
        
        return "\n".join(summary_parts)
    
    def multi_topic_research(self, topics: List[str], research_type: str = "technology_review") -> Dict[str, Any]:
        """Conduct research on multiple related topics"""
        print(f"🔬 Multi-topic research: {len(topics)} topics")
        print(f"Topics: {', '.join(topics)}")
        
        results = {
            "topics": topics,
            "research_type": research_type,
            "individual_results": {},
            "comparative_analysis": "",
            "methodology": f"Multi-topic {research_type}"
        }
        
        # Research each topic individually
        for topic in topics:
            print(f"\n--- Researching: {topic} ---")
            results["individual_results"][topic] = self.conduct_research(topic, research_type)
        
        # Generate comparative analysis
        if len(topics) > 1:
            comparison_query = f"Compare and contrast {', '.join(topics)} in terms of their key features, use cases, advantages, and limitations."
            
            try:
                comparison_result = self.rag.query(comparison_query)
                results["comparative_analysis"] = comparison_result["answer"]
            except Exception as e:
                results["comparative_analysis"] = f"Comparative analysis failed: {e}"
        
        return results
    
    def get_research_statistics(self) -> Dict[str, Any]:
        """Get statistics about research activities"""
        stats = self.rag.get_system_stats()
        
        return {
            "total_queries": sum(tool["execution_count"] for tool in stats["tool_statistics"].values()),
            "tools_used": [name for name, tool in stats["tool_statistics"].items() if tool["execution_count"] > 0],
            "most_used_tool": max(stats["tool_statistics"].items(), key=lambda x: x[1]["execution_count"])[0] if stats["tool_statistics"] else None,
            "agent_type": stats["agent_type"],
            "system_capabilities": {
                "web_search": stats["web_search_enabled"],
                "rag_components": stats["rag_components_available"],
                "tools_available": stats["tools_count"]
            }
        }


def demo_research_assistant():
    """Demonstrate the research assistant capabilities"""
    print("🎓 Research Assistant Demo")
    print("=" * 50)
    
    # Create research assistant
    assistant = ResearchAssistant(enable_web_search=False)
    
    # Demo 1: Technology review
    print("\n🔬 Demo 1: Technology Review")
    result1 = assistant.conduct_research("machine learning", "technology_review")
    
    print(f"\nResearch Results:")
    print(f"Topic: {result1['topic']}")
    print(f"Type: {result1['research_type']}")
    print(f"Areas investigated: {len(result1['findings'])}")
    
    for area, finding in result1['findings'].items():
        if finding.get('success'):
            print(f"✅ {finding['question'][:60]}...")
        else:
            print(f"❌ {finding['question'][:60]}...")
    
    print(f"\nSummary Preview:")
    print(result1['summary'][:300] + "..." if len(result1['summary']) > 300 else result1['summary'])
    
    # Demo 2: Market analysis
    print(f"\n\n💼 Demo 2: Market Analysis")
    result2 = assistant.conduct_research("electric vehicles", "market_analysis")
    
    print(f"\nMarket Analysis Results:")
    print(f"Successfully completed: {sum(1 for f in result2['findings'].values() if f.get('success', False))} areas")
    
    # Demo 3: Multi-topic comparison
    print(f"\n\n🔄 Demo 3: Multi-Topic Comparison")
    topics = ["neural networks", "decision trees"]
    result3 = assistant.multi_topic_research(topics, "comparative_analysis")
    
    print(f"\nComparative Research Results:")
    print(f"Topics compared: {len(result3['topics'])}")
    for topic in result3['topics']:
        success_count = sum(1 for f in result3['individual_results'][topic]['findings'].values() if f.get('success', False))
        print(f"  {topic}: {success_count} successful investigations")
    
    if result3['comparative_analysis']:
        print(f"\nComparison Preview:")
        print(result3['comparative_analysis'][:200] + "..." if len(result3['comparative_analysis']) > 200 else result3['comparative_analysis'])
    
    # Show statistics
    print(f"\n📊 Research Session Statistics:")
    stats = assistant.get_research_statistics()
    print(f"Total queries processed: {stats['total_queries']}")
    print(f"Tools utilized: {', '.join(stats['tools_used'])}")
    print(f"Most used tool: {stats['most_used_tool']}")
    
    return assistant


def interactive_research_session():
    """Interactive research session"""
    print("\n🎯 Interactive Research Session")
    print("=" * 40)
    print("Enter research topics and let the agent investigate!")
    print("Commands: 'quit' to exit, 'stats' for statistics, 'types' for research types")
    
    assistant = ResearchAssistant()
    research_types = list(assistant.research_templates.keys()) + ["general"]
    
    while True:
        try:
            user_input = input("\n🔬 Research topic: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Research session ended!")
                break
            elif user_input.lower() == 'stats':
                stats = assistant.get_research_statistics()
                print(f"\n📊 Session Statistics:")
                print(f"Queries: {stats['total_queries']}")
                print(f"Tools used: {', '.join(stats['tools_used']) if stats['tools_used'] else 'None'}")
                continue
            elif user_input.lower() == 'types':
                print(f"\n📋 Available research types:")
                for i, rtype in enumerate(research_types, 1):
                    print(f"  {i}. {rtype}")
                continue
            elif not user_input:
                continue
            
            # Get research type
            print(f"Available types: {', '.join(research_types)}")
            research_type = input("Research type (or press Enter for 'general'): ").strip()
            if not research_type:
                research_type = "general"
            
            if research_type not in research_types:
                print(f"⚠️  Unknown type '{research_type}', using 'general'")
                research_type = "general"
            
            print(f"\n🔍 Researching '{user_input}' using {research_type} approach...")
            result = assistant.conduct_research(user_input, research_type)
            
            print(f"\n📋 Research Summary:")
            print(result['summary'])
            
            # Ask if user wants details
            if input("\n🔍 Show detailed findings? (y/N): ").lower().startswith('y'):
                for area, finding in result['findings'].items():
                    print(f"\n--- {finding.get('question', area)} ---")
                    print(finding.get('answer', 'No answer available'))
        
        except KeyboardInterrupt:
            print("\n👋 Research session ended!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main function"""
    print("🎓 Welcome to the Research Assistant Demo!")
    print("This example shows how to build a sophisticated research assistant using agentic RAG.\n")
    
    try:
        # Run demonstration
        assistant = demo_research_assistant()
        
        # Offer interactive mode
        response = input("\n🎯 Would you like to try interactive research? (y/N): ").strip().lower()
        if response.startswith('y'):
            interactive_research_session()
        
        print(f"\n🎉 Research Assistant demo completed!")
        print(f"\n💡 Key takeaways:")
        print(f"  • Agentic RAG can handle complex, multi-step research tasks")
        print(f"  • Plan-execute agents are great for structured workflows")
        print(f"  • Templates help standardize research approaches")
        print(f"  • Multi-topic analysis enables comparative research")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print(f"\n💡 Make sure you have installed the requirements:")
        print(f"  pip install -r ../../requirements.txt")


if __name__ == "__main__":
    main()
