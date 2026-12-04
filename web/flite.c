#include "flite.h"
#include <stdio.h>

cst_voice *register_cmu_us_kal16(const char *directory);

static cst_voice *local_voice(void) {
    static cst_voice *voice;
    if (!voice) {
        flite_init();
        voice = register_cmu_us_kal16(NULL);
    }
    return voice;
}

const char *derive(const char *text) {
    static char segments[256];
    cst_voice *voice = local_voice();
    cst_utterance *utterance = voice ? flite_synth_text(text, voice) : NULL;
    if (!utterance) return "";
    cst_relation *relation = utt_relation(utterance, "Segment");
    size_t used = 0;
    segments[0] = '\0';
    for (cst_item *item = relation ? relation_head(relation) : NULL; item; item = item_next(item)) {
        int n = snprintf(segments + used, sizeof(segments) - used, "%s ", item_name(item));
        if (n < 0 || (size_t)n >= sizeof(segments) - used) {
            segments[0] = '\0';
            break;
        }
        used += (size_t)n;
    }
    delete_utterance(utterance);
    return segments;
}

int render(const char *phones) {
    cst_voice *voice = local_voice();
    return voice && flite_phones_to_speech(phones, voice, "/reference.wav") > 0 ? 0 : 1;
}
