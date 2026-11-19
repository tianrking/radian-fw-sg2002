#pragma once
/* AI worker thread: pulls RGB frames from the platform's AI tap, runs the active model and
 * pushes detection JSON to the subscribed client. It is the only owner of the AiDetector. */
void *ai_worker_thread(void *arg);
