#pragma once

#include <unordered_map>

// key = table row id, value = buffer pool slot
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
        std::unordered_map<int, ListNode*> nodes;
        int cap;
        int size;
        ListNode* start;
        ListNode* end;

        LRUCache(int capacity);
        int get(int key);              // -1 on miss
        void put(int key, int value);
        int evict();                   // removes the LRU entry, returns its value (-1 if empty)
};
