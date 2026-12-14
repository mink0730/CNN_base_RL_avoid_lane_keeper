#pragma once

#include <cstddef>
#include <cstdint>

namespace qnx_gpio {

enum class Direction : unsigned {
    input = 0,
    output = 1,
};

enum class Pull : unsigned {
    off = 0,
    down = 1,
    up = 2,
};

enum class Level : unsigned {
    low = 0,
    high = 1,
};

enum class Edge : unsigned {
    rising = 1,
    falling = 2,
    both = 3,
};

class Client {
public:
    Client();
    ~Client();

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    bool is_open() const;
    bool setup(unsigned gpio, Direction direction);
    bool setup_with_pull(unsigned gpio, Direction direction, Pull pull);
    bool write(unsigned gpio, Level level);
    bool add_edge_event(unsigned gpio, int connection_id, Edge edge, int event_id);

private:
    bool send(void* message, std::size_t size, bool receive_reply = false);
    int fd_;
};

}  // namespace qnx_gpio

