#include "flite.h"

cst_voice *register_cmu_us_kal16(const char *directory);

int render(const char *phones) {
    static cst_voice *voice;
    if (!voice) {
        flite_init();
        voice = register_cmu_us_kal16(NULL);
    }
    return voice && flite_phones_to_speech(phones, voice, "/reference.wav") > 0 ? 0 : 1;
}
