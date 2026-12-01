class LRUCache {

private:

    struct ListNode {
        ListNode *prev;
        ListNode *next;
        int key;
        int value;

        ListNode(int k, int v) : prev(nullptr), next(nullptr), key(k), value(v) {}
    };



public:

    unordered_map<int, ListNode*> nodes;
    int cap;
    int size;
    ListNode* start;
    ListNode* end;

    LRUCache(int capacity) {
        cap = capacity;
        size = 0;
        start = nullptr;
        end = nullptr;
    }
    
    int get(int key) {
        if (nodes.find(key) == nodes.end()) return -1;
        ListNode* n = nodes[key];

        if (n != start) {
            if (n == end) end = end->prev;
            if (n->prev) n->prev->next = n->next;
            if (n->next) n->next->prev = n->prev;

            n->prev = nullptr;
            n->next = start;
            if (start) start->prev = n;
            start = n;
        }

        if (!end) end = start;

        return n->value;
    }
    
    void put(int key, int value) {
        if (nodes.find(key) != nodes.end()) {
            ListNode* node = nodes[key];
            node->value = value;
            get(key); 
            return;
        }

        ListNode* newNode = new ListNode(key, value);
        newNode->next = start;
        if (start) start->prev = newNode;
        start = newNode;
        if (!end) end = newNode;

        nodes[key] = newNode;
        size++;

        if (size > cap) {
            nodes.erase(end->key);
            ListNode* prevEnd = end->prev;
            if (prevEnd) prevEnd->next = nullptr;
            delete end;
            end = prevEnd;
            size--;
        }
    }
};

/**
 * Your LRUCache object will be instantiated and called as such:
 * LRUCache* obj = new LRUCache(capacity);
 * int param_1 = obj->get(key);
 * obj->put(key,value);
 */