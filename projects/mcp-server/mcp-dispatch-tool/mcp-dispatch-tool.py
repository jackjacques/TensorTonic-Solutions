def dispatch_mcp_tool(name: str, arguments: dict, documents: dict, orders: dict) -> dict:
    """
    Returns isError and a one-item content list containing type and text.
    """
    isError = False
    content = []
    text = ""
    if name == "search_docs" :
        query = arguments["query"].lower()
        matches = []
        for topic, doc_text in documents.items():
            if topic in query or query in topic : 
                matches.append(doc_text)
        if len(matches)>0:
            text = " ".join(matches)
        else:
            text = "No matching document found."
        content.append({"type": "text", "text": text})
    elif name == "get_order_status":
        for order in arguments :
            if arguments[order] not in orders:
                text = "Order not found."
            else :
                text = orders.get(arguments[order])
            content.append({"type": "text", "text": text})
    else : 
        isError = True
        texts = []
        texts.append("Unknown tool:")
        texts.append(name)
        text = " ".join(texts)
        content.append({"type": "text", "text": text})
    return {"isError": isError, "content": content}