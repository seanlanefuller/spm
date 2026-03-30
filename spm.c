// Word-level Sparse Predictive Memory (SPM)
// Compile: cc -O3 -std=c99 -o spm spm_word_level.c -lm

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

#define MAX_TOKENS 65536
#define MAX_WORD_LEN 64
#define MAX_CONTEXT 1024

typedef struct {
    char *word;
    int id;
} TokenEntry;

TokenEntry token_dict[MAX_TOKENS];
int token_count = 0;

// SPM structures
typedef struct {
    int *counts;
} Location;

typedef struct {
    Location *locs;
    size_t M;
    int H;
    int max_order;
} SPM;

// --- Tokenization / Dictionary ---

void normalize_word(char *w) {
    for (int i = 0; w[i]; i++)
        if (w[i] >= 'A' && w[i] <= 'Z') w[i] += 'a'-'A';
}

int get_token_id(const char *word) {
    for (int i = 0; i < token_count; i++) {
        if (token_dict[i].word && !strcmp(word, token_dict[i].word)) {
            return token_dict[i].id;
        }
    }
    if (token_count >= MAX_TOKENS) return -1;
    token_dict[token_count].word = strdup(word);
    if (!token_dict[token_count].word) {
        fprintf(stderr, "Error allocating memory for token word\n");
        return -1;
    }
    token_dict[token_count].id = token_count;
    return token_count++;
}

// Tokenize file into token IDs
int tokenize_file(const char *filename, int *out_tokens, int max_tokens) {
    for (int i=0; i<max_tokens; i++) out_tokens[i] = -1;
    FILE *f = fopen(filename, "r");
    if (!f) { perror("fopen"); exit(1); }
    int ntok = 0;
    char buf[MAX_WORD_LEN];
    int len = 0;
    int c;
    while ((c = fgetc(f)) != EOF) {
        c = tolower(c);
        if (c >= 'a' && c <= 'z') {
            if (len < MAX_WORD_LEN-1) buf[len++] = c;
        } else {
            if (len > 0) {
                buf[len] = 0; // Ensure null-termination
                int id = get_token_id(buf);
                if (id >= 0 && ntok < max_tokens) out_tokens[ntok++] = id;
                len = 0;
            }
            if (c == ' ' || c == '\n' || c == '\t' || c == '.') {
                char punc[2] = {(char)c,0};
                int id = get_token_id(punc);
                if (id >= 0 && ntok < max_tokens) out_tokens[ntok++] = id;
            }
        }
    }
    if (len > 0) {
        buf[len] = 0; // Ensure null-termination
        int id = get_token_id(buf);
        if (id >= 0 && ntok < max_tokens) out_tokens[ntok++] = id;
    }
    fclose(f);
    return ntok;
}

// --- SPM functions ---

static unsigned long long xorshift64(unsigned long long *s) {
    unsigned long long x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static int randu(SPM *spm, int n) { return (int)(xorshift64(&spm->M) % n); }

static size_t hash_tokens(const int *ctx, int len, int h, size_t M) {
    unsigned long long x = 1469598103934665603ULL ^ h;
    for (int i = 0; i < len; i++) {
        x ^= (unsigned long long)ctx[i];
        x *= 1099511628211ULL;
    }
    return x % M;
}

SPM *spm_create(size_t M, int H, int max_order) {
    SPM *m = calloc(1,sizeof(SPM));
    m->M = M;
    m->H = H;
    m->max_order = max_order;
    m->locs = calloc(M,sizeof(Location));
    for (size_t i=0;i<M;i++) m->locs[i].counts = calloc(MAX_TOKENS,sizeof(int));
    return m;
}

void spm_free(SPM *m) {
    for (size_t i=0;i<m->M;i++) free(m->locs[i].counts);
    free(m->locs);
    free(m);
}

void spm_update(SPM *m, const int *ctx, int order, int token_id) {
    int len = order;
    for (int h=0; h<m->H; h++) {
        size_t idx = hash_tokens(ctx + (len>0?len:0) - len, len, h, m->M);
        if (m->locs[idx].counts[token_id] < 65535) m->locs[idx].counts[token_id]++;
    }
}

void spm_predict(SPM *m, const int *ctx, double *probs) {
    for (int i=0;i<MAX_TOKENS;i++) probs[i]=0.0;
    double total_weight = 0.0;
    for (int order=0; order<=m->max_order; order++) {
        int len = order;
        double local[MAX_TOKENS] = {0}, local_sum=0.0;
        for (int h=0; h<m->H; h++) {
            size_t idx = hash_tokens(ctx + (len>0?len:0)-len, len, h, m->M);
            for (int t=0;t<token_count;t++) {
                if (m->locs[idx].counts[t]>0) {
                    local[t] += m->locs[idx].counts[t];
                    local_sum += m->locs[idx].counts[t];
                }
            }
        }
        if (local_sum>0) {
            double w = pow(0.5,(double)(m->max_order-order));
            total_weight += w;
            for (int t=0;t<token_count;t++) probs[t] += w*(local[t]/local_sum);
        }
    }
    if (total_weight>0) for (int t=0;t<token_count;t++) probs[t]/=total_weight;
    else for (int t=0;t<token_count;t++) probs[t]=1.0/token_count;
}

// --- Evaluation mode ---

void spm_eval(SPM *m, const int *tokens, int ntokens, int max_order) {
    double logloss=0.0;
    int correct1=0, correct5=0;
    for (int i=max_order;i<ntokens;i++) {
        double probs[MAX_TOKENS];
        spm_predict(m, tokens+i-max_order, probs);
        int true_id = tokens[i];
        double p = probs[true_id];
        if (p<1e-12) p=1e-12;
        logloss += -log2(p);

        int rank=1;
        for (int t=0;t<token_count;t++) if (probs[t]>probs[true_id]) rank++;
        if (rank==1) correct1++;
        if (rank<=5) correct5++;

        for (int o=0;o<=max_order;o++) spm_update(m, tokens+i-o, o, true_id);
    }
    int N = ntokens - max_order;
    printf("Eval on %d tokens:\n", N);
    printf("  Cross-entropy: %.4f bits/token\n", logloss/N);
    printf("  Perplexity:    %.4f\n", pow(2.0,logloss/N));
    printf("  Top-1 acc:     %.2f%%\n", 100.0*correct1/N);
    printf("  Top-5 acc:     %.2f%%\n", 100.0*correct5/N);
}

// --- Prompted generation ---

void spm_generate(SPM *m, const char *prompt, int n_tokens) {
    int ctx[MAX_CONTEXT], ctx_len=0;
    char buf[MAX_WORD_LEN]; int buf_len=0;

    for (int i=0;prompt[i];i++) {
        char c = tolower(prompt[i]);
        if (isalnum(c) || c=='\''||c=='-') buf[buf_len++] = c;
        else {
            if (buf_len>0) { buf[buf_len]=0; int id=get_token_id(buf); ctx[ctx_len++]=id; printf("%s", token_dict[id].word); buf_len=0; }
            if (!isspace(c)) { int id=get_token_id((char[2]){c,0}); ctx[ctx_len++]=id; printf("%c", c); }
            else printf(" ");
        }
    }
    if (buf_len>0) { buf[buf_len]=0; int id=get_token_id(buf); ctx[ctx_len++]=id; printf("%s", token_dict[id].word); }

    double probs[MAX_TOKENS];
    for (int i=0;i<n_tokens;i++) {
        spm_predict(m, ctx, probs);
        double r = ((double)rand()/RAND_MAX), acc=0.0;
        int next=0;
        for (int t=0;t<token_count;t++) { acc+=probs[t]; if (r<=acc) { next=t; break; } }
        printf(" %s", token_dict[next].word);
        if (ctx_len<MAX_CONTEXT) ctx[ctx_len++]=next;
        else { memmove(ctx,ctx+1,(MAX_CONTEXT-1)*sizeof(int)); ctx[MAX_CONTEXT-1]=next; }
    }
    printf("\n");
}

// --- Main ---

void usage() {
    fprintf(stderr,"Usage: spm -m <memory> -h <H> -order <max_order> -train <train_file> [-eval <eval_file>] [-prompt <text>] [-gen <n_tokens>]\n");
}

int main(int argc, char **argv) {
    size_t mem = 500000;
    int H = 3;
    int max_order = 4;
    char *train_file = NULL;
    char *eval_file = NULL;
    char *prompt = NULL;
    int gen_tokens = 0;

    printf("Word-level Sparse Predictive Memory (SPM)\n");

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m")) mem = atol(argv[++i]);
        else if (!strcmp(argv[i], "-h")) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-order")) max_order = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-train")) train_file = argv[++i];
        else if (!strcmp(argv[i], "-eval")) eval_file = argv[++i];
        else if (!strcmp(argv[i], "-prompt")) prompt = argv[++i];
        else if (!strcmp(argv[i], "-gen")) gen_tokens = atoi(argv[++i]);
        else { usage(); return 1; }
    }

    if (!train_file) { usage(); return 1; }

    srand((unsigned int)time(NULL));

    // Tokenize training data
    printf("Tokenizing training data...\n");
    int *train_tokens = malloc(sizeof(int) * 10000);
    int ntokens = tokenize_file(train_file, train_tokens, 10000);
    printf("Loaded %d tokens from %s\n", ntokens, train_file);

    // Create SPM
    printf("Creating SPM with M=%zu, H=%d, max_order=%d\n", mem, H, max_order);
    SPM *m = spm_create(mem, H, max_order);

    // Train
    printf("Training SPM...\n");
    for (int i = max_order; i < ntokens; i++) {
        for (int o = 0; o <= max_order; o++) spm_update(m, train_tokens + i - o, o, train_tokens[i]);
    }
    printf("Training complete.\n");

    // Evaluate
    printf("Evaluating SPM...\n");
    if (eval_file) {
        int *eval_tokens = malloc(sizeof(int) * 10000);
        if (eval_tokens == NULL) {
            fprintf(stderr, "Error allocating memory for eval_tokens\n");
            return 1;
        }
        int n_eval = tokenize_file(eval_file, eval_tokens, 10000);
        spm_eval(m, eval_tokens, n_eval, max_order);
        free(eval_tokens);
    }

    // Generate
    printf("Generating text...\n");
    if (prompt && gen_tokens > 0) {
        spm_generate(m, prompt, gen_tokens);
    }

    printf("Freeing resources...\n");
    free(train_tokens);
    spm_free(m);
    printf("Done.\n");
    return 0;
}
