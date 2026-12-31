from app.fakes import MemoryStore
from store_contract import StoreContract


class TestMemoryStore(StoreContract):  # test 37, fast half
    def make(self):
        return MemoryStore()
