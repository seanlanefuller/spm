CC = cc
CFLAGS = -O3 -std=c99
TARGET = spm
SRC = spm.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) -lm

clean:
	rm -f $(TARGET)
