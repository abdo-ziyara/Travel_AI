from langgraph.checkpoint.memory import MemorySaver

class CheckpointManager:
    async def get_async_checkpointer(self):
        return MemorySaver()

def get_checkpoint_manager():
    return CheckpointManager()