// Message-passing protocol between sonar_server (owns the HC-SR04) and its clients
// (avoid_drive --sonar-ipc).
//
//   client: coid = name_open(sonar_ipc::kName, 0)
//           MsgSend(coid, Request{kGetReadings, 0, last_seq}, Reply)
//   server: replies with the readings newer than last_seq (oldest first, at most kMaxReadings).
//           If there is none yet, the reply is held until the next measurement completes, so a
//           client loop of MsgSend calls wakes once per reading (every 60 ms) without polling.
//
// Times are CLOCK_MONOTONIC seconds, which all processes on the Pi share, so a client can compare
// completion_s with its own camera capture times.
#pragma once

#include <cstdint>
#include <sys/iomsg.h>

namespace sonar_ipc {

constexpr const char* kName = "raspbot_sonar";
constexpr std::uint16_t kGetReadings = _IO_MAX + 1;   // private message types start above _IO_MAX
constexpr std::uint32_t kMaxReadings = 8;

struct Request {
    std::uint16_t type;          // kGetReadings
    std::uint16_t zero;
    std::uint32_t after_seq;     // last sequence number the client has; 0 = none yet
};

struct Reading {
    double completion_s;         // falling echo edge (or the timeout time when there was no echo)
    double raw_cm;               // NaN = no echo (timeout); not yet checked against 2 cm / range
};

struct Reply {
    std::uint32_t last_seq;      // sequence number of readings[count - 1]
    std::uint32_t count;
    Reading readings[kMaxReadings];
};

}  // namespace sonar_ipc
