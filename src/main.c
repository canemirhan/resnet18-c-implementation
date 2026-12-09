#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "resnet18.h"
#include "image_io.h"
#include "tensor_io.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static uint32_t read_little_endian_u32(const unsigned char *bytes)
{
    return (uint32_t)bytes[0] |
           (uint32_t)bytes[1] << 8 |
           (uint32_t)bytes[2] << 16 |
           (uint32_t)bytes[3] << 24;
}

static int evaluate_paths(const char *weights_path)
{
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1) {
        fprintf(stderr, "cannot set stdin to binary mode\n");
        return 1;
    }
#endif

    ResNet18 *model = resnet18_load(weights_path);
    if (!model) return 1;

    size_t samples = 0;
    size_t top1_correct = 0;
    size_t top5_correct = 0;
    size_t top10_correct = 0;
    size_t top25_correct = 0;
    double loss_sum = 0.0;
    int status = 0;
    float logits[1000];

    for (;;) {
        unsigned char header[8];
        size_t header_size = fread(header, 1, sizeof(header), stdin);
        if (header_size == 0 && feof(stdin)) break;
        if (header_size != sizeof(header)) {
            fprintf(stderr, "incomplete evaluation record header\n");
            status = 1;
            break;
        }

        uint32_t label = read_little_endian_u32(header);
        uint32_t path_size = read_little_endian_u32(header + 4);
        if (label >= 1000 || path_size == 0 || path_size > 32767) {
            fprintf(stderr, "invalid evaluation record\n");
            status = 1;
            break;
        }

        char *path = malloc((size_t)path_size + 1);
        if (!path) {
            fprintf(stderr, "out of memory while reading evaluation record\n");
            status = 1;
            break;
        }
        if (fread(path, 1, path_size, stdin) != path_size) {
            fprintf(stderr, "incomplete evaluation image path\n");
            free(path);
            status = 1;
            break;
        }
        path[path_size] = '\0';

        float *input = load_image_chw(path);
        if (!input) {
            free(path);
            status = 1;
            break;
        }
        free(path);

        resnet18_forward(model, input, logits);
        free(input);

        int top_indices[25];
        float top_values[25];
        for (int rank = 0; rank < 25; rank++) {
            top_indices[rank] = -1;
            top_values[rank] = -INFINITY;
        }
        int best = 0;
        float max_logit = logits[0];
        for (int i = 0; i < 1000; i++) {
            if (!isfinite(logits[i])) {
                fprintf(stderr, "non-finite logit while evaluating sample %zu\n",
                        samples);
                status = 1;
                break;
            }
            if (logits[i] > max_logit) max_logit = logits[i];
            if (logits[i] > logits[best]) best = i;
            for (int rank = 0; rank < 25; rank++) {
                if (logits[i] > top_values[rank]) {
                    for (int shift = 24; shift > rank; shift--) {
                        top_values[shift] = top_values[shift - 1];
                        top_indices[shift] = top_indices[shift - 1];
                    }
                    top_values[rank] = logits[i];
                    top_indices[rank] = i;
                    break;
                }
            }
        }
        if (status) break;

        double exp_sum = 0.0;
        for (int i = 0; i < 1000; i++)
            exp_sum += exp((double)logits[i] - max_logit);
        loss_sum += (double)max_logit + log(exp_sum) - logits[label];
        top1_correct += best == (int)label;
        for (int i = 0; i < 5; i++)
            if (top_indices[i] == (int)label) {
                top5_correct++;
                break;
            }
        for (int i = 0; i < 10; i++)
            if (top_indices[i] == (int)label) {
                top10_correct++;
                break;
            }
        for (int i = 0; i < 25; i++)
            if (top_indices[i] == (int)label) {
                top25_correct++;
                break;
            }
        samples++;
        printf("PROGRESS %zu\n", samples);
        fflush(stdout);
    }

    if (ferror(stdin)) {
        fprintf(stderr, "error reading evaluation records\n");
        status = 1;
    }
    if (!status && samples == 0) {
        fprintf(stderr, "no evaluation samples received\n");
        status = 1;
    }
    if (!status) {
        printf("{\"samples\":%zu,\"top1_accuracy\":%.9g,"
               "\"top5_accuracy\":%.9g,\"top10_accuracy\":%.9g,"
               "\"top25_accuracy\":%.9g,\"cross_entropy\":%.9g}\n",
               samples,
               (double)top1_correct / samples,
               (double)top5_correct / samples,
               (double)top10_correct / samples,
               (double)top25_correct / samples,
               loss_sum / samples);
    }
    resnet18_free(model);
    return status;
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[2], "--evaluate-stdin") == 0)
        return evaluate_paths(argv[1]);

    /*
     * argc: komut satırındaki toplam parça sayısı.
     * argv[0]: program adı.
     * argv[1]: RN18 ağırlık dosyası.
     * argv[2]: görüntü yolu veya --raw-input seçeneği.
     * argv[3]: görüntü yolu ya da ham tensör yolu.
     * argv[4]: sınıf isimleri dosyası.
     * argv[5]: isteğe bağlı ham logits çıktı dosyası.
     */
    if (argc < 4 ||
        (strcmp(argv[2], "--raw-input") == 0 && argc < 5)) {
        fprintf(stderr, "usage: %s weights.bin image.jpg classes.txt [logits.bin]\n"
                        "   or: %s weights.bin --raw-input input.bin classes.txt [logits.bin]\n"
                        "   or: %s weights.bin --evaluate-stdin\n"
                        "hint: use scripts/preprocess_image.py for exact torchvision preprocessing\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }
    /* m, ağırlıkları ve model katmanlarını tutan heap belleğidir. */
    ResNet18 *m = resnet18_load(argv[1]);
    /* x, modelin beklediği normalize edilmiş 3x224x224 CHW girişidir. */
    float *x = strcmp(argv[2], "--raw-input") == 0
        ? load_input_tensor(argv[3])
        : load_image_chw(argv[2]);
    if (!m || !x) return 1;

    /* labels[sinif_indeksi], o ImageNet sınıfının adıdır. */
    static char labels[1000][128];
    const char *classes_path = strcmp(argv[2], "--raw-input") == 0 ? argv[4] : argv[3];
    FILE *lf = fopen(classes_path, "r");
    if (!lf) { perror(classes_path); free(x); resnet18_free(m); return 1; }
    /* labels[i], ImageNet sınıf indeks i'nin metin karşılığıdır. */
    for (int i = 0; i < 1000 && fgets(labels[i], 128, lf); i++)
        labels[i][strcspn(labels[i], "\r\n")] = 0;
    fclose(lf);

    /* logits[i], i indeksli sınıfın softmax öncesi ham skorudur. */
    float logits[1000];
    resnet18_forward(m, x, logits);
    const char *logits_path =
        strcmp(argv[2], "--raw-input") == 0
            ? (argc >= 6 ? argv[5] : NULL)
            : (argc >= 5 ? argv[4] : NULL);
    if (logits_path && write_logits_tensor(logits_path, logits) != 0) {
        free(x);
        resnet18_free(m);
        return 1;
    }

    /* mx: taşmayı önlemek için çıkarılan en büyük ham skor.
     * sum: softmax paydası; olasılıkların toplamı bununla normalize edilir. */
    float mx = logits[0], sum = 0.f;
    /* Softmax öncesi maksimumu çıkarmak taşma riskini azaltır. */
    for (int i = 1; i < 1000; i++) if (logits[i] > mx) mx = logits[i];
    for (int i = 0; i < 1000; i++) { logits[i] = expf(logits[i] - mx); sum += logits[i]; }
    for (int i = 0; i < 1000; i++) logits[i] /= sum;

    for (int r = 0; r < 10; r++) {           /* r: sonuç sırası, 0'dan 9'a. */
        int best = 0;
        for (int i = 1; i < 1000; i++) if (logits[i] > logits[best]) best = i;
        /* best, logits dizisinin indeksidir; labels[best] sınıf adını verir. */
        printf("%d. %-30s %6.4f%%\n", r + 1, labels[best], logits[best] * 100.f);
        logits[best] = -1.f;
    }
    free(x); resnet18_free(m);
    return 0;
}