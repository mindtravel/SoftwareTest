#pragma once
#include <fstream>
#include <string>
#include <vector>
#include <sstream>

class CSVExporter {
    std::ofstream ofs;
public:
    explicit CSVExporter(const std::string& filepath) {
        ofs.open(filepath);
    }
    bool is_open() const { return ofs.is_open(); }

    void write_header(const std::vector<std::string>& cols) {
        for (size_t i = 0; i < cols.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << cols[i];
        }
        ofs << "\n";
    }

    template<typename... Args>
    void write_row(Args... values) {
        int dummy[] = { (ofs << values << ",", 0)... };
        (void)dummy;
        ofs.seekp(-1, std::ios::cur);
        ofs << "\n";
    }

    void close() { ofs.close(); }
};
