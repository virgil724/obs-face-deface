#include "safety-monitor.hpp"

#include <obs-module.h>

extern struct obs_source_info face_deface_filter_info;

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-face-deface", "en-US")

MODULE_EXPORT const char *obs_module_description(void)
{
	return "Masks faces in real time using MediaPipe face detection";
}

bool obs_module_load(void)
{
	obs_register_source(&face_deface_filter_info);
	obs_register_source(&safety_monitor_source_info);
	blog(LOG_INFO, "[face-deface] loaded version %s", PLUGIN_VERSION);
	return true;
}
