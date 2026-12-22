"""Add an optional prediction-dump hook to the unmodified benchmark."""
from pathlib import Path
s=Path('stock.cpp').read_text()
i=s.index('            // Touching',s.index('else if (mode == "infer")'))
setup='''double sink = 0.0;
            std::ofstream audit;
            if(auto f=std::getenv("DUMP_FP32")) audit.open(f,std::ios::binary);'''
dump='''if (audit.is_open()) audit.write(reinterpret_cast<const char*>(forward_propagation.get_outputs().as_matrix().data()),batch*sizeof(float));
                        sink += forward_propagation'''
assert 'double sink = 0.0;' in s[i:]
assert 'sink += forward_propagation' in s[i:]
Path('reference.cpp').write_text(s[:i]+s[i:].replace('double sink = 0.0;',setup,1).replace('sink += forward_propagation',dump,1))
