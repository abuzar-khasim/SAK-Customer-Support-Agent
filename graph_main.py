from langgraph.graph import StateGraph,START,END

from state import CustomerSupportState

from nodes import (retrieve_node,generate_node)

graph_builder = StateGraph(CustomerSupportState)

# creating nodes


graph_builder.add_node(
    "retrieve",retrieve_node
 )
graph_builder.add_node(
    "generate",generate_node
)

# connecting nodes : creating edges

graph_builder.add_edge(START,"retrieve")
graph_builder.add_edge("retrieve","generate")
graph_builder.add_edge("generate",END)

# compile

graph = graph_builder.compile()

# debug
if __name__ == "__main__":

    while True:
        question = input("\n Customer :")

        if question.lower() == "exit":
            print("You EXITED the Agent.")
            break

        result = graph.invoke({
            "question":question
            }
            )
        print(f"\n Bot :{result["answer"]}")