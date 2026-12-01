#include "lfu_cache.h"

LFUCache::LFUCache(int capacity) {
    cap = capacity;
    size = 0; 
    minFrequency = 0;
}
    


float* LFUCache::get(int key) {
    const auto it = cache.find(key);
    if (it == cache.end()) return nullptr;

    const int f = it->second.first;
    const auto iter = it->second.second;
    const auto kv = *iter;
    frequencies[f].erase(iter);
    if (frequencies[f].empty()) {
        frequencies.erase(f);

        if (minFrequency == f) {
            minFrequency++;
        }
    }

    insert(key, f + 1, kv.second);
    return kv.second;
}

void LFUCache::put(int key, float* value) {
    if (cap <= 0) {
        return;
    }
    const auto it = cache.find(key);
    if (it != cache.end()) {
        it->second.second->second = value;
        get(key);
        return;
    }
    if (cap == cache.size()) {
        cache.erase(frequencies[minFrequency].front().first);
        frequencies[minFrequency].pop_front();

        if (frequencies[minFrequency].empty()) {
            frequencies.erase(minFrequency);
        }
    }

    minFrequency = 1;
    insert(key, 1, value);
}