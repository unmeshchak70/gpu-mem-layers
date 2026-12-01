#include <unordered_map>

class LRUCache {
    private:

    struct ListNode {
        ListNode *prev;
        ListNode *next;
        int key;
        float* value;

        ListNode(int k, float* v) : prev(nullptr), next(nullptr), key(k), value(v) {}
    };

    public:
        std::unordered_map<int, ListNode*> nodes;
        int cap;
        int size;
        ListNode* start;
        ListNode* end;

        LRUCache(int capacity);
        float* get(int key);
        void put(int key, float* value);
};

