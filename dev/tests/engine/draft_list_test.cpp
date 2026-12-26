// The draft head's list from a file (model::DraftList): what a file may hold, and what names it.
#include "TestChecks.hpp"
#include "model/DraftList.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using splash::model::DraftList;
using splash::model::DraftListInfo;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kRows = TEXT_PROXY_BASE_ROWS, kVocabulary = 262144;

std::vector<uint32_t> ownNumbers() {
  std::vector<uint32_t> tokens(kRows);
  std::iota(tokens.begin(), tokens.end(), 0u);
  return tokens;
}

std::string lines(const std::vector<uint32_t> &tokens) {
  std::string text;
  for (const uint32_t token : tokens) text += std::to_string(token) + '\n';
  return text;
}

void aListKeepsItsRows() {
  auto tokens = ownNumbers();
  tokens[1000] = 40000;
  tokens[kRows - 1] = kVocabulary - 1;
  // A base token may move, too.
  tokens[2000] = 1000;
  std::string text = lines(tokens);
  const auto holds = [&](const std::string &file) {
    const auto list = DraftList::parse(file, kVocabulary);
    return std::vector<uint32_t>(list.tokens().begin(), list.tokens().end()) == tokens;
  };
  require(holds(text), "a list lost its rows");
  text.pop_back();
  require(holds(text), "a list without its last line's end is refused");
  require(DraftListInfo(tokens).changed == 3 && DraftListInfo(tokens).rows == kRows, "wrong rows or changes");
}

void theHashIsOfTheRowsInOrder() {
  // FNV-1a of the bytes 01 00 00 00 02 01 00 00, which other tools compute the same way.
  uint64_t expected = 14695981039346656037ULL;
  for (const uint8_t byte : {1, 0, 0, 0, 2, 1, 0, 0}) expected = (expected ^ byte) * 1099511628211ULL;
  require(DraftListInfo(std::vector<uint32_t>{1, 258}).hash == expected, "wrong hash");
  auto swapped = ownNumbers();
  std::swap(swapped[5000], swapped[5001]);
  require(DraftListInfo(ownNumbers()).changed == 0, "the default list differs from itself");
  require(DraftListInfo(swapped).hash != DraftListInfo(ownNumbers()).hash, "the hash misses the order");
}

void aBadListIsRefusedWithItsLine() {
  const auto refused = [](const std::function<void(std::vector<uint32_t> &)> &edit, const char *reason) {
    auto tokens = ownNumbers();
    edit(tokens);
    rejects([&] { static_cast<void>(DraftList::parse(lines(tokens), kVocabulary)); }, reason, "a bad list is taken");
  };
  refused([](auto &tokens) { tokens[1000] = kVocabulary; }, "line 1001 is past the vocabulary");
  refused([](auto &tokens) { tokens[3000] = 2999; }, "line 3001 repeats a token");
  refused([](auto &tokens) { std::swap(tokens[998], tokens[999]); }, "line 999 moves a control token");
  refused([](auto &tokens) { tokens.push_back(40000); }, "line 32769 is one too many");
  refused([](auto &tokens) { tokens.pop_back(); }, "32767 lines, not 32768");
  const std::string good = lines(ownNumbers());
  for (const char *line : {"", "x", "-1", "12 ", "5\r", "4294967296"})
    rejects([&] { static_cast<void>(DraftList::parse(std::string(line) + '\n' + good, kVocabulary)); },
            "line 1 is not a token id", "a line that is no id is taken");
  rejects([] { static_cast<void>(DraftList::parse("", kVocabulary)); }, "0 lines", "an empty list is taken");
}

void theEnvironmentNamesTheFile() {
  const auto read = [] { return DraftList::fromEnvironment(kVocabulary); };
  const std::string path = std::filesystem::temp_directory_path() / ("draft-list-" + std::to_string(getpid()));
  ::unsetenv("SPLASH_LAB_DRAFT_LIST");
  ::setenv("SPLASH_LAB", "1", 1);
  require(!read(), "a list without a file");
  ::setenv("SPLASH_LAB_DRAFT_LIST", path.c_str(), 1);
  rejects([&] { static_cast<void>(read()); }, "cannot be read", "a missing file is passed over");
  auto tokens = ownNumbers();
  tokens[1000] = 40000;
  std::ofstream(path) << lines(tokens);
  const auto list = read();
  require(list && list->tokens()[1000] == 40000, "the file's list is not read");
  ::setenv("SPLASH_LAB", "0", 1);
  require(!read(), "a list without the lab");
  ::setenv("SPLASH_LAB", "1", 1);
  std::ofstream(path) << "0\n";
  rejects([&] { static_cast<void>(read()); }, path + ": 1 lines", "a bad file does not say which");
  std::filesystem::remove(path);
}

} // namespace

int main() {
  try {
    aListKeepsItsRows();
    theHashIsOfTheRowsInOrder();
    aBadListIsRefusedWithItsLine();
    theEnvironmentNamesTheFile();
  } catch (const std::exception &error) {
    std::cerr << "draft_list_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "draft_list_test: PASS\n";
  return 0;
}
