#pragma once
/* UDP text control protocol (see protocol/PROTOCOL.md).
 * Thread entry. arg points at the bound UDP control socket (int). */
void *udp_ctrl_thread(void *arg);
