#include "lru_cache.h"

LRUCache::LRUCache(int capacity) {
    cap = capacity;
    size = 0;
    start = nullptr;
    end = nullptr;
}

int LRUCache::get(int key) {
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

void LRUCache::put(int key, int value) {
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

    if (size > cap) evict();
}

int LRUCache::evict() {
    if (!end) return -1;
    ListNode* n = end;
    end = n->prev;
    if (end) end->next = nullptr;
    else start = nullptr;
    nodes.erase(n->key);
    int v = n->value;
    delete n;
    size--;
    return v;
}
