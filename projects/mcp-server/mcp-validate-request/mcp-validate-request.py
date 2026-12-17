def build_jsonrpc_request(request_id, method: str, params) -> dict:
    """
    Returns a request dictionary with jsonrpc, id, method and optional params.
    """
    output = {
        "jsonrpc" : "2.0",
        "id" : request_id,
        "method" : method,
    }
    if params is not None:
        output["params"] = params
    return output