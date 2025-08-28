"""
Basic Agentic RAG Demo - Getting Started with Agents
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from agentic_rag import create_agentic_rag


def basic_demo():
    """Basic demonstration of agentic RAG capabilities"""
    print("🎯 Basic Agentic RAG Demo")
    print("=" * 40)
    
    # Create a simple agentic RAG system
    print("🚀 Creating agentic RAG system...")
    rag = create_agentic_rag(
        agent_type="react",
        enable_web_search=False,
        max_iterations=5
    )
    
    # Show system information
    print(f"\n📋 System Information:")
    stats = rag.get_system_stats()
    print(f"  Agent Type: {stats['agent_type']}")
    print(f"  Max Iterations: {stats['max_iterations']}")
    print(f"  Available Tools: {stats['tools_count']}")
    
    # List available tools
    print(f"\n🛠️  Available Tools:")
    tools = rag.get_available_tools()
    for tool in tools:
        print(f"  • {tool['name']}: {tool['description']}")
    
    # Test basic queries
    test_queries = [
        "What is 15 + 27 * 3?",
        "Convert 32 celsius to fahrenheit",
        "What is the square root of 144?",
        "Calculate the mean of [10, 20, 30, 40, 50]"
    ]
    
    print(f"\n🤔 Testing Basic Queries:")
    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Test {i} ---")
        print(f"Query: {query}")
        
        try:
            result = rag.query(query)
            print(f"Answer: {result['answer']}")
            print(f"Success: {result.get('success', True)}")
            print(f"Steps: {result.get('iterations', 0)}")
            
            # Show reasoning trace (abbreviated)
            if result.get('trace'):
                print("Agent Reasoning:")
                for step in result['trace']:
                    action_type = step.get('action', {}).get('action_type', 'unknown')
                    print(f"  Step {step['step_number']}: {action_type}")
        
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n✅ Basic demo completed!")
    return rag


def interactive_demo():
    """Interactive demo where user can ask questions"""
    print("\n🎮 Interactive Mode")
    print("=" * 40)
    print("Ask questions and see how the agent reasons through them!")
    print("Type 'quit' to exit, 'help' for tips, 'stats' for system info")
    
    rag = create_agentic_rag(agent_type="react", max_iterations=7)
    
    while True:
        try:
            user_input = input("\n🤖 Ask me anything: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\n💡 Try these types of questions:")
                print("  • Math: 'What is 25 * 17 + 100?'")
                print("  • Unit conversion: 'Convert 100 km to miles'")
                print("  • Statistics: 'Find the median of [1,2,3,4,5,6,7,8,9]'")
                print("  • Text analysis: 'Analyze sentiment: I hate this product'")
                continue
            elif user_input.lower() == 'stats':
                stats = rag.get_system_stats()
                print(f"\n📊 System Stats:")
                print(f"  Tools used: {sum(tool['execution_count'] for tool in stats['tool_statistics'].values())}")
                for tool_name, tool_stats in stats['tool_statistics'].items():
                    if tool_stats['execution_count'] > 0:
                        print(f"  {tool_name}: {tool_stats['execution_count']} times")
                continue
            elif not user_input:
                continue
            
            print(f"\n🤔 Processing: {user_input}")
            result = rag.query(user_input)
            
            print(f"\n💡 Answer: {result['answer']}")
            
            if result.get('trace'):
                print(f"\n🔍 Agent Reasoning ({result.get('iterations', 0)} steps):")
                for step in result['trace']:
                    action = step.get('action', {})
                    reasoning = step.get('reasoning', '')[:80] + "..." if len(step.get('reasoning', '')) > 80 else step.get('reasoning', '')
                    print(f"  {step['step_number']}. {reasoning}")
                    
                    if action.get('tool_name'):
                        print(f"     → Used tool: {action['tool_name']}")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def agent_comparison_demo():
    """Compare different agent types"""
    print("\n🔬 Agent Comparison Demo")
    print("=" * 40)
    
    test_query = "What is the square root of 256 plus 15 times 3?"
    
    agent_types = ["react", "plan_execute", "self_rag"]
    
    for agent_type in agent_types:
        print(f"\n--- Testing {agent_type.upper()} Agent ---")
        
        try:
            rag = create_agentic_rag(agent_type=agent_type, max_iterations=5)
            result = rag.query(test_query)
            
            print(f"Answer: {result['answer']}")
            print(f"Steps: {result.get('iterations', 0)}")
            print(f"Success: {result.get('success', True)}")
            
            # Show different agent behaviors
            if agent_type == "plan_execute" and 'plan' in result:
                print(f"Plan created: {len(result['plan'])} steps")
            elif agent_type == "self_rag" and 'reflections' in result:
                print(f"Self-reflections: {len(result['reflections'])}")
        
        except Exception as e:
            print(f"❌ {agent_type} agent failed: {e}")
    
    print(f"\n✅ Agent comparison completed!")


def main():
    """Main demo function"""
    print("🎭 Welcome to the Basic Agentic RAG Demo!")
    print("This demo shows how to use different agent types and capabilities.\n")
    
    try:
        # Run basic demo
        rag = basic_demo()
        
        # Agent comparison
        agent_comparison_demo()
        
        # Interactive mode
        response = input("\n🎮 Would you like to try interactive mode? (y/N): ").strip().lower()
        if response.startswith('y'):
            interactive_demo()
        
        print(f"\n🎉 Demo completed! You can now:")
        print(f"  • Explore other examples in this directory")
        print(f"  • Modify agent types and parameters")
        print(f"  • Add your own documents to the knowledge base")
        print(f"  • Create custom tools for specific tasks")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print(f"\n💡 Make sure you have installed the requirements:")
        print(f"  pip install -r ../../requirements.txt")


if __name__ == "__main__":
    main()
