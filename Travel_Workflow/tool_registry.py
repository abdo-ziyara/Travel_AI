class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register_tool(self, name, tool_func):
        self.tools[name] = tool_func

    def get_tool(self, name):
        return self.tools.get(name)