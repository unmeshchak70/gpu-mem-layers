#include <unordered_map>
#include <list>

class LFUCache {
    public:
        std::unordered_map<int, std::list<std::pair<int, float*>>> frequencies;
        std::unordered_map<int, std::pair<int, std::list<std::pair<int, float*>>::iterator>> cache;
        int cap;
        int size;
        int minFrequency;

        LFUCache(int capacity);
        float* get(int key);
        void put(int key, float* value);

        void insert(int key, int frequency, float* value) {
            frequencies[frequency].push_back({key, value});
            cache[key] = {frequency, --frequencies[frequency].end()};
        }
};

